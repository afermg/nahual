"""Check the PhenoProfiler IPC wrapper against the upstream inference recipe."""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from models import PhenoProfiler
from skimage.transform import resize

from nahual.process import dispatch_setup_process


def check(launcher, weights=None, device="cpu"):
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 65536, size=(2, 5, 480, 512), dtype=np.uint16)
    reference = torch.tensor(
        np.stack(
            [
                np.stack(
                    [resize(plane, (448, 448), anti_aliasing=True) for plane in image]
                )
                for image in pixels
            ]
        ),
        dtype=torch.float32,
        device=device,
    )
    model = PhenoProfiler()
    setup, process = dispatch_setup_process("phenoprofiler")

    with tempfile.TemporaryDirectory() as temporary:
        if weights is None:
            weights = Path(temporary) / "synthetic.pt"
            torch.save(model.state_dict(), weights)
        else:
            model.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        model.eval().to(device)
        with torch.inference_mode():
            expected = (
                model.image_projection(model.image_encoder(reference)).cpu().numpy()
            )

        sock = Path(temporary) / "pheno.ipc"
        address = f"ipc://{sock}"
        with subprocess.Popen([launcher, address, "--weights", str(weights)]) as server:
            try:
                deadline = time.monotonic() + 30
                while not sock.exists():
                    if server.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("PhenoProfiler server did not start")
                    time.sleep(0.05)

                info = setup({"device": device}, address=address, timeout_ms=60_000)
                assert info["channels"] == ["DNA", "ER", "RNA", "AGP", "Mito"]
                assert info["embedding_dim"] == 672
                try:
                    process(pixels[:, :4], address=address, timeout_ms=10_000)
                except RuntimeError as error:
                    assert "five channels" in str(error)
                else:
                    raise AssertionError("Expected a channel-count error")

                for batch in (pixels, pixels[:, :, None]):
                    actual = process(batch, address=address, timeout_ms=60_000)
                    assert actual.shape == (2, 672) and actual.dtype == np.float32
                    assert np.isfinite(actual).all()
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            finally:
                server.terminate()
                server.wait(timeout=10)


if __name__ == "__main__":
    check(*sys.argv[1:])
