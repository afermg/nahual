"""Serve the official PhenoProfiler checkpoint over Nahual."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pynng
import torch
import trio
from models import PhenoProfiler
from skimage.transform import resize

from nahual.server import responder

DEFAULT_ADDRESS = "ipc:///tmp/phenoprofiler.ipc"
INPUT_SIZE = (448, 448)
CHANNELS = ("DNA", "ER", "RNA", "AGP", "Mito")


def prepare_pixels(pixels: np.ndarray) -> np.ndarray:
    """Convert NCYX or singleton-Z NCZYX images to upstream float32 input."""
    if pixels.ndim == 5 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if pixels.ndim != 4 or pixels.shape[1] != len(CHANNELS) or not pixels.size:
        raise ValueError(
            "Expected nonempty NCYX or NCZYX with Z=1 and five channels "
            f"(DNA, ER, RNA, AGP, Mito); got {pixels.shape}"
        )
    if pixels.dtype.kind == "f":
        if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
            raise ValueError("Floating-point images must be finite and in [0, 1]")
    elif pixels.dtype.kind != "u":
        raise ValueError("Images must contain unsigned integers or floats in [0, 1]")

    prepared = np.empty((*pixels.shape[:2], *INPUT_SIZE), dtype=np.float32)
    for image_index, image in enumerate(pixels):
        for channel_index, plane in enumerate(image):
            prepared[image_index, channel_index] = resize(
                plane, INPUT_SIZE, anti_aliasing=True
            )
    return prepared


@torch.inference_mode()
def process(pixels: np.ndarray, model: PhenoProfiler, device: torch.device):
    batch = torch.from_numpy(prepare_pixels(pixels)).to(device)
    return model.image_projection(model.image_encoder(batch)).cpu().numpy()


def setup(*, weights: Path, device: str | None = None):
    target = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if target.type not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda[:index]")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use the CUDA app with a working driver")

    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = PhenoProfiler()
    model.load_state_dict(state)
    model.eval().to(target)
    return partial(process, model=model, device=target), {
        "model": "PhenoProfiler",
        "device": str(target),
        "channels": CHANNELS,
        "embedding_dim": model.image_projection.projection.out_features,
    }


async def serve(address: str, weights: Path):
    def load_model(device=None):
        return setup(weights=weights, device=device)

    with pynng.Rep0(listen=address, recv_max_size=0) as socket:
        print(f"PhenoProfiler server listening on {address}", flush=True)
        await responder(socket, setup=load_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", nargs="?", default=DEFAULT_ADDRESS)
    parser.add_argument("--weights", type=Path, required=True, help="Local checkpoint")
    args = parser.parse_args()
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        parser.error(f"checkpoint not found: {weights}")
    try:
        trio.run(serve, args.address, weights)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
