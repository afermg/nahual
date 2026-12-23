"""Serve Cellpose segmentation over Nahual."""

import argparse
from functools import partial

import numpy as np
import pynng
import torch
import trio
from cellpose import version
from cellpose.models import CellposeModel

from nahual.server import responder

DEFAULT_ADDRESS = "ipc:///tmp/cellpose.ipc"


def process_pixels(pixels, *, model, return_2d=True, channel_axis=None, **options):
    if not pixels.size or pixels.ndim not in (2, 3, 4):
        raise ValueError(f"Expected a nonempty image or Z stack; got {pixels.shape}")

    is_stack = pixels.ndim == 4 or (pixels.ndim == 3 and channel_axis is None)
    options.setdefault("z_axis", 0 if is_stack else None)
    options.setdefault("stitch_threshold", 0.1 if options["z_axis"] is not None else 0)
    if options["z_axis"] is not None and not (
        options.get("do_3D", False) or options["stitch_threshold"] > 0
    ):
        raise ValueError("Z stacks require either stitching or do_3D=True")

    masks, _, _ = model.eval(pixels, channel_axis=channel_axis, **options)
    if return_2d and masks.ndim == 3:
        masks = masks.max(axis=0)
        foreground = masks > 0
        masks[foreground] = np.unique(masks[foreground], return_inverse=True)[1] + 1
    elif not return_2d and options["z_axis"] is not None and masks.ndim == 2:
        masks = masks[np.newaxis]
    return masks


def setup(device=None, setup_kwargs=None, execution_kwargs=None):
    model_options = {"pretrained_model": "cpsam_v2", **(setup_kwargs or {})}
    target = model_options.pop("device", device)
    prefer_gpu = model_options.pop("gpu", True)
    if target is None:
        target = "cuda" if prefer_gpu and torch.cuda.is_available() else "cpu"
    elif isinstance(target, int):
        target = f"cuda:{target}"
    target = torch.device(target)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but PyTorch cannot access it")

    execution_options = {"return_2d": True, **(execution_kwargs or {})}
    model = CellposeModel(device=target, **model_options)
    return partial(process_pixels, model=model, **execution_options), {
        "cellpose_version": version,
        "setup": {
            **model_options,
            "device": str(target),
            "pretrained_model": str(model.pretrained_model),
        },
        "execution": execution_options,
    }


async def serve(address):
    with pynng.Rep0(listen=address, recv_max_size=0) as socket:
        print(f"Cellpose {version} server listening on {address}", flush=True)
        await responder(socket, setup=setup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", nargs="?", default=DEFAULT_ADDRESS)
    try:
        trio.run(serve, parser.parse_args().address)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
