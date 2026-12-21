"""Request PhenoProfiler embeddings from a running Nahual server."""

import argparse

import numpy as np

from nahual.process import dispatch_setup_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", default="ipc:///tmp/phenoprofiler.ipc")
    args = parser.parse_args()

    setup, process = dispatch_setup_process("phenoprofiler")
    print(setup({}, address=args.address))
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 65536, size=(2, 5, 1, 512, 512), dtype=np.uint16)
    embeddings = process(pixels, address=args.address)
    print(embeddings.shape)


if __name__ == "__main__":
    main()
