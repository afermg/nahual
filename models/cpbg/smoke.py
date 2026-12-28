"""Check the pinned CP-BG-Bench exports over a temporary Nahual socket."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from nahual.process import Client
from prepare import EXPORTS, HERE


def check(client, models):
    channels = (
        ["DNA", "ER", "RNA", "AGP", "Mito"]
        if "_JUMP_" in models[0]
        else ["DNA", "ER", "AGP_actin", "RNA", "Mito", "AGP_membrane"]
    )
    pixels = np.random.default_rng(42).integers(
        0, 256, size=(1, len(channels), 224, 224), dtype=np.uint8
    )
    info = client.setup({"model": models, "channels": channels})
    assert [item["model"] for item in info["models"]] == models
    result = client.process(pixels)
    assert result.shape == (1, info["embedding_dim"]) == (1, 128 * len(models))
    assert result.dtype == np.float32 and np.isfinite(result).all()
    for item in info["models"]:
        block = result[:, item["start"] : item["stop"]]
        np.testing.assert_allclose(np.linalg.norm(block, axis=1), 1, atol=1e-6)
    single = client.setup({"model": models[0], "channels": channels[::-1]})
    assert single["embedding_dim"] == 128
    reverse = np.ascontiguousarray(pixels[:, ::-1, None], dtype=np.float32) / 255
    actual = client.process(reverse, shared_memory=True)
    np.testing.assert_allclose(actual, result[:, :128], atol=1e-6)
    print("Passed:", *models, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "weights")
    parser.add_argument("--all", action="store_true", help="Require all 36 exports")
    args = parser.parse_args()
    groups = defaultdict(list)
    for name in EXPORTS:
        if args.all or (args.root / name).is_dir():
            groups[name.split("_")[1], name.split("_")[-1]].append(name)
    if not groups:
        parser.error("No exports; stage weights with prepare.py or specify --root")
    with tempfile.TemporaryDirectory() as temporary:
        socket = Path(temporary) / "cpbg.ipc"
        address = f"ipc://{socket}"
        command = [sys.executable, HERE / "server.py", address, "--root", args.root]
        with subprocess.Popen(command) as server:
            try:
                deadline = time.monotonic() + 90
                while not socket.exists():
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Server did not start")
                    time.sleep(0.05)
                with Client(address, timeout_ms=180_000) as client:
                    for models in groups.values():
                        check(client, models)
            finally:
                server.terminate()


if __name__ == "__main__":
    main()
