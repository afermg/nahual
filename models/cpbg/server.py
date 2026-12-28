"""Serve one or more CP-BG-Bench image encoders on prepared single-cell views."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pynng
import torch
from torch.nn.functional import normalize
from torchvision.transforms.functional import resize
import trio

from nahual.server import responder
from prepare import DATASET, EXPORTS, HERE, REVISION, RUNTIME, STEM, UPSTREAM, checked

JUMP = ("DNA", "AGP", "ER", "Mito", "RNA")
RXRX = ("DNA", "ER", "AGP_actin", "RNA", "Mito", "AGP_membrane")
DIM = 128


def selection(model, channels):
    names = [model] if isinstance(model, str) else model
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name in EXPORTS for name in names)
    ):
        raise ValueError("Expected CP-BG-Bench config ID(s); see prepare.py --list")
    if len(set(names)) != len(names):
        raise ValueError("Repeated config IDs")
    groups = {(name.split("_")[1], name.split("_")[-1]) for name in names}
    if len(groups) != 1:
        raise ValueError("A batch must use one dataset and one view (C, CD, S or SD)")
    dataset, view = groups.pop()
    expected = JUMP if dataset == "JUMP" else RXRX
    if len(channels) != len(expected) or set(channels) != set(expected):
        raise ValueError(f"Expected exactly these channels for {dataset}: {expected}")
    return names, view, [channels.index(channel) for channel in expected]


def load(root, name, device):
    if not RUNTIME.is_dir():
        raise RuntimeError("Run prepare.py to install the pinned inference sources")
    if str(RUNTIME) not in sys.path:
        sys.path.insert(0, str(RUNTIME))
    from cp_bg_bench_model.encoders import image_encoders
    from cp_bg_bench_model.lora import LoraConfig

    stem = root / name / STEM
    entry = EXPORTS[name]
    sidecar = checked(stem.with_suffix(".json"), entry["config_sha256"])
    checkpoint = checked(stem.with_suffix(".pth"), entry["weights_sha256"])
    config = json.loads(sidecar.read_text())
    params = config["encoder_config"]
    params["lora"] = LoraConfig(**params["lora"])
    if params["name"] == "dinov3":
        params.update(pretrained=False, timm_name=params["timm_name"].split("/")[-1])
    elif params["name"] == "openphenom":
        params["hf_model"] = str(RUNTIME / "openphenom/config.json")
    else:
        for key in ("channel_names", "protein_bundle_priority"):
            params[key] = tuple(params[key])
    cfg = getattr(image_encoders, config["encoder_config_class"])(**params)
    wrapper = torch.nn.Module()
    wrapper.encoder = image_encoders.build_encoder_from_config(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    wrapper.load_state_dict(state, strict=True, assign=True)
    return wrapper.encoder.eval().to(device), cfg.image_size


@torch.inference_mode()
def process(pixels, *, encoders, order, device):
    if pixels.ndim == 5 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    if (
        pixels.ndim != 4
        or pixels.shape[1:] != (len(order), 224, 224)
        or not pixels.size
    ):
        raise ValueError(
            f"Expected nonempty (N, {len(order)}, 224, 224) cell crops, got {pixels.shape}"
        )
    if pixels.dtype == np.uint8:
        pixels = pixels.astype(np.float32) / 255.0
    elif (
        pixels.dtype.kind != "f"
        or not np.isfinite(pixels).all()
        or pixels.min() < 0
        or pixels.max() > 1
    ):
        raise ValueError("Expected uint8 or finite floating-point pixels in [0, 1]")
    batch = torch.from_numpy(
        np.ascontiguousarray(pixels[:, order], dtype=np.float32)
    ).to(device)
    inputs = {224: batch}
    outputs = []
    for encoder, size in encoders:
        if size not in inputs:
            inputs[size] = resize(batch, [size, size], antialias=True)
        result = encoder(inputs[size])
        if result.shape != (len(batch), DIM):
            raise ValueError(f"Unexpected encoder output: {result.shape}")
        outputs.append(normalize(result.float(), dim=1))
    features = torch.cat(outputs, dim=1).cpu().numpy()
    if not np.isfinite(features).all():
        raise ValueError("Non-finite CP-BG-Bench embedding")
    return features


def setup(*, root, device, model, channels):
    names, view, order = selection(model, channels)
    encoders = [load(root, name, device) for name in names]
    return partial(process, encoders=encoders, order=order, device=device), {
        "dataset": DATASET,
        "revision": REVISION,
        "code_revision": UPSTREAM,
        "device": str(device),
        "channels": channels,
        "view": view,
        "embedding_dim": DIM * len(names),
        "models": [
            {
                "model": name,
                "start": index * DIM,
                "stop": (index + 1) * DIM,
                "sha256": EXPORTS[name]["weights_sha256"],
            }
            for index, name in enumerate(names)
        ],
    }


async def serve(address, root, device):
    with pynng.Rep0(listen=address, recv_max_size=0) as socket:
        print(f"CP-BG-Bench server listening on {address}", flush=True)

        def configure(model, channels):
            return setup(root=root, device=device, model=model, channels=channels)

        await responder(socket, setup=configure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", nargs="?", default="ipc:///tmp/cpbg.ipc")
    parser.add_argument("--root", type=Path, default=HERE / "weights")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("Use cpu or cuda[:index]")
    try:
        trio.run(serve, args.address, args.root.expanduser().resolve(), device)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
