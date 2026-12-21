"""Serve the upstream Cell Painting CNN v1 with the Nahual array protocol."""

import argparse
from pathlib import Path

import pynng
import trio

from nahual.server import responder

from encoder import (
    CHANNELS,
    CHECKPOINT_SHA256,
    FEATURE_DIM,
    UPSTREAM_REVISION,
    Encoder,
    nuclei_centroids,
)


async def serve(address, weights):
    encoder = None

    def setup(channels, mode="crops", device="cpu", batch_size=16, threads=3):
        nonlocal encoder
        if tuple(channels) != CHANNELS:
            raise ValueError(f"Reorder channels to {CHANNELS} before processing")
        if mode not in {"crops", "site-labels"}:
            raise ValueError("mode must be crops or site-labels")
        replacement = Encoder(
            weights, device=device, batch_size=batch_size, threads=threads
        )
        if encoder is not None:
            encoder.close()
        encoder = replacement

        def profile_labeled_site(pixels):
            if pixels.ndim != 3 or pixels.shape[0] != len(CHANNELS) + 1:
                raise ValueError(
                    "Expected CYX: five stains followed by one uint16 nucleus label plane"
                )
            _, centers = nuclei_centroids(pixels[-1])
            return encoder.profile_site(pixels[:-1].transpose(1, 2, 0), centers)

        process = encoder.profile_crops if mode == "crops" else profile_labeled_site
        return process, dict(
            model="Cell Painting CNN v1",
            layer="pool5",
            mode=mode,
            device=device,
            channels=CHANNELS,
            embedding_dim=FEATURE_DIM,
            checkpoint_sha256=CHECKPOINT_SHA256,
            upstream_revision=UPSTREAM_REVISION,
        )

    try:
        with pynng.Rep0(listen=address, recv_max_size=0) as socket:
            await responder(socket, setup=setup)
    finally:
        if encoder is not None:
            encoder.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "address",
        help="Private Nahual endpoint, e.g. ipc:///tmp/private/deepprofiler.ipc",
    )
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"checkpoint not found: {args.weights}")
    try:
        trio.run(serve, args.address, args.weights.resolve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
