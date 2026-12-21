"""Rootless Podman deployment; Nix runs inside each self-contained image.

Run ``python -m nahual.containers --help`` or ``nahual-container --help``.
No container engine, daemon, or model is imported/started at import time.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


def models() -> list[dict]:
    """Return the ordered, revision-pinned deployment catalogue."""
    catalogue = json.loads(
        files("nahual").joinpath("container_models.json").read_text()
    )
    return [
        dict(model, nahual_revision=catalogue["nahual_revision"])
        for model in catalogue["models"]
    ]


def get_model(name: str) -> dict:
    for model in models():
        if model["name"] == name:
            return model
    raise ValueError(f"Unknown model {name!r}; use 'nahual-container list'.")


def require_recipe(model: dict) -> None:
    if model["status"] != "recipe":
        raise ValueError(
            f"{model['name']}: OCI support is {model['status']}. "
            + model.get("note", "No validated archive recipe yet.")
        )


def image_reference(model: dict) -> str:
    # Explicit registry and full model/protocol pins; the runtime suffix keeps
    # the Nix-backed images distinct from the earlier direct-exec archives.
    return (
        f"ghcr.io/afermg/nahual-{model['image']}:"
        f"{model['revision']}-{model['nahual_revision']}-nix1"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_archive(model: dict, output: Path) -> None:
    """Build a pinned upstream recipe and export a self-contained archive."""
    require_recipe(model)
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists():
        raise ValueError(f"Refusing to overwrite {output} or its checksum.")
    # Inputs (including the protocol pin) are resolved in the bundled lock.
    # Overriding an upstream root flake on the command line can erase self.rev,
    # producing an image labelled 'unknown'; our recipes never rely on that.
    ref = f"path:{files('nahual').joinpath('oci')}#{model['image']}"
    result = subprocess.run(
        [
            "nix",
            "build",
            ref,
            "--no-link",
            "--print-out-paths",
            "--no-write-lock-file",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    paths = result.stdout.strip().splitlines()
    if len(paths) != 1 or not Path(paths[0]).is_file():
        raise ValueError(f"Expected one container archive from {ref}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(paths[0], output)
    digest = file_sha256(output)
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{digest}  {output.name}\n"
    )
    print(
        json.dumps(
            {
                "model": model["name"],
                "source": f"github:{model['repository']}/{model['revision']}",
                "recipe": ref,
                "nahual_revision": model["nahual_revision"],
                "sha256": digest,
                "archive": str(output),
                "image": image_reference(model),
            }
        )
    )


def load_archive(model: dict, archive: Path, sha256: str) -> None:
    """Verify bytes and upstream source label, then assign the pinned local tag."""
    require_recipe(model)
    if not re.fullmatch(r"[a-fA-F0-9]{64}", sha256):
        raise ValueError("--sha256 must be a 64-character SHA-256 digest.")
    if file_sha256(archive) != sha256.lower():
        raise ValueError("Archive SHA-256 mismatch; refusing to load it.")
    subprocess.run(["podman", "load", "--input", str(archive.resolve())], check=True)
    source = f"localhost/nahual/{model['image']}:local"
    verify_image(model, source)
    subprocess.run(["podman", "tag", source, image_reference(model)], check=True)


def pull_image(model: dict) -> None:
    """Pull a versioned GHCR image and check its model, protocol, and runtime."""
    require_recipe(model)
    reference = image_reference(model)
    subprocess.run(["podman", "pull", reference], check=True)
    verify_image(model, reference)


def verify_image(model: dict, reference: str) -> None:
    result = subprocess.run(
        [
            "podman",
            "image",
            "inspect",
            "--format",
            "{{json .Config.Labels}}",
            reference,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    labels = json.loads(result.stdout) or {}
    if (
        labels.get("org.opencontainers.image.revision") != model["revision"]
        or labels.get("org.opencontainers.image.source")
        != f"https://github.com/{model['repository']}"
    ):
        raise ValueError("Image source/revision labels do not match the catalogue pin.")
    if (
        model.get("protocol", "nng") == "nng"
        and labels.get("org.nahual.protocol.revision") != model["nahual_revision"]
    ):
        raise ValueError(
            "Image Nahual protocol label does not match the catalogue pin."
        )
    if labels.get("org.nahual.runtime") != "nix-offline-v1":
        raise ValueError("Image does not use the expected offline Nix runtime.")


def run_command(
    model: dict,
    *,
    port: int = 5555,
    name: str | None = None,
    cache: str | None = None,
    gpu: str | None = None,
    ipc_dir: Path | None = None,
    models_dir: Path | None = None,
    detach: bool = False,
) -> list[str]:
    """Construct a shell-free, loopback-only Podman invocation.

    IPC bind mounts share a socket directory, NOT /dev/shm. The optional Nahual
    shared-memory data plane is deliberately not enabled across containers.
    """
    require_recipe(model)
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    name = name or f"nahual-{model['name']}"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Invalid container name.")
    volume = cache or f"{name}-cache"
    # Cache is a named volume, not an arbitrary -v expression. This prevents
    # accidental host mounts and gives Podman control over rootless ownership.
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", volume):
        raise ValueError("--cache must be a Podman named volume, not a host path.")
    command = [
        "podman",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--env",
        "NVIDIA_VISIBLE_DEVICES=void",
        "--volume",
        f"{volume}:/tmp/nahual",
    ]
    if detach:
        command.append("--detach")
    if gpu is not None:
        if not re.fullmatch(r"all|[0-9]+|GPU-[a-zA-Z0-9-]+|MIG-[a-zA-Z0-9/-]+", gpu):
            raise ValueError("--gpu expects 'all', a GPU index, or an NVIDIA UUID.")
        command += ["--device", f"nvidia.com/gpu={gpu}"]
    container_port = model.get("port", 5555)
    if ipc_dir is None:
        command += ["--publish", f"127.0.0.1:{port}:{container_port}"]
        address = f"tcp://0.0.0.0:{container_port}"
    else:
        if model.get("protocol", "nng") != "nng":
            raise ValueError("IPC socket mode is only supported for NNG servers.")
        directory = ipc_dir.expanduser().resolve()
        if not directory.is_dir() or ":" in str(directory) or "," in str(directory):
            raise ValueError(
                "--ipc-dir must be an existing directory without ':' or ','."
            )
        command += ["--volume", f"{directory}:/run/nahual:Z"]
        address = "ipc:///run/nahual/server.ipc"
    if models_dir is not None:
        directory = models_dir.expanduser().resolve()
        if not directory.is_dir() or ":" in str(directory) or "," in str(directory):
            raise ValueError(
                "--models-dir must be an existing directory without ':' or ','."
            )
        command += ["--volume", f"{directory}:/models:ro,Z"]
    command.append(image_reference(model))
    if model.get("protocol", "nng") == "nng":
        command.extend(model.get("command", ["default"]))
        command.append(address)
    return command


def wait_for_server(address: str, timeout_seconds: float = 120) -> None:
    """Wait for an NNG handshake, without sending a setup/inference request.

    A TCP connection alone is not readiness: Podman's port forwarder can accept
    it while Python is still importing. An asynchronous NNG dial retries until
    the real backend completes its handshake. No model is loaded by this probe.
    """
    import math
    import threading
    import pynng

    if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise ValueError("Readiness timeout must be finite and non-negative.")
    if timeout_seconds == 0:
        return
    ready = threading.Event()
    with pynng.Req0() as probe:
        probe.add_post_pipe_connect_cb(lambda _pipe: ready.set())
        try:
            probe.dial(address, block=False)
        except pynng.NNGException as error:
            raise RuntimeError(
                f"Cannot connect to NNG server at {address}: {error}"
            ) from error
        if not ready.wait(timeout_seconds):
            raise TimeoutError(
                f"No NNG server became ready at {address} within {timeout_seconds:g}s"
            )


def smoke(model: dict, address: str, device: str, timeout_ms: int) -> dict:
    """Setup + real inference; weight/license scope is explicit in the catalogue."""
    import numpy as np
    from nahual.process import dispatch_setup_process

    spec = model.get("smoke")
    if not spec:
        raise ValueError(f"No automatic inference smoke test for {model['name']} yet.")
    setup, process = dispatch_setup_process(model["name"])
    parameters = dict(spec["setup"])
    if spec.get("device_parameter", True):
        parameters["device"] = device
    info = setup(parameters, address=address, timeout_ms=timeout_ms)
    for path, expected in spec.get("info_expect", {}).items():
        actual = info
        for key in path.split("."):
            if not isinstance(actual, dict) or key not in actual:
                raise ValueError(f"Setup did not report required field {path!r}")
            actual = actual[key]
        if actual != expected:
            raise ValueError(f"Setup reported {path}={actual!r}, expected {expected!r}")
    pixels = np.random.default_rng(42).random(spec["input_shape"], dtype=np.float32)
    if spec.get("gaussian"):
        yy, xx = np.mgrid[:128, :128]
        pixels = np.exp(-((yy - 64) ** 2 + (xx - 64) ** 2) / 400).astype(np.float32)[
            None
        ]
    result = process(pixels, address=address, timeout_ms=timeout_ms)
    if list(result.shape) != spec["output_shape"] or not np.isfinite(result).all():
        raise ValueError(
            f"Invalid output: shape={result.shape}, expected={spec['output_shape']}"
        )
    if spec.get("integer") and not np.issubdtype(result.dtype, np.integer):
        raise ValueError(f"Expected integer instance labels, got {result.dtype}")
    return {
        "model": model["name"],
        "setup": info,
        "shape": list(result.shape),
        "dtype": str(result.dtype),
        "finite": True,
        "weights": spec.get("weights", "pretrained"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    listing = actions.add_parser(
        "list", help="List recipes and pending work in priority order"
    )
    listing.add_argument("--json", action="store_true")
    build = actions.add_parser(
        "build", help="Maintainer: export an archive (requires Nix)"
    )
    build.add_argument("model")
    build.add_argument("--output", type=Path, required=True)
    load = actions.add_parser(
        "load", help="Verify and load a trusted archive (no Nix needed)"
    )
    load.add_argument("model")
    load.add_argument("archive", type=Path)
    load.add_argument("--sha256", required=True)
    pull = actions.add_parser("pull", help="Pull a pinned image from GHCR")
    pull.add_argument("model")
    run = actions.add_parser(
        "run", help="Run a pulled or loaded image using rootless Podman"
    )
    run.add_argument("model")
    run.add_argument("--port", type=int, default=5555)
    run.add_argument("--name")
    run.add_argument("--cache", help="Persistent Podman named volume")
    run.add_argument(
        "--gpu", nargs="?", const="all", help="NVIDIA CDI device (default: CPU)"
    )
    run.add_argument(
        "--ipc-dir", type=Path, help="Share only this socket directory instead of TCP"
    )
    run.add_argument(
        "--models-dir", type=Path, help="Read-only checkpoint directory at /models"
    )
    run.add_argument("--detach", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    check = actions.add_parser(
        "smoke",
        help="Run setup + inference (weight scope is explicit in the catalogue)",
    )
    check.add_argument("model")
    check.add_argument("--address", default="tcp://127.0.0.1:5555")
    check.add_argument("--device", default="cpu")
    check.add_argument("--timeout-ms", type=int, default=900000)
    check.add_argument(
        "--wait-seconds",
        type=float,
        default=120,
        help="Wait for NNG readiness before setup (0 disables waiting)",
    )
    args = parser.parse_args(argv)
    try:
        if args.action == "list":
            if args.json:
                print(json.dumps(models(), indent=2))
            else:
                for model in models():
                    print(
                        f"{model['name']:16} {model['status']:8} {model['group']}"
                        + (f" — {model['note']}" if model.get("note") else "")
                    )
        else:
            model = get_model(args.model)
            if args.action == "build":
                build_archive(model, args.output)
            elif args.action == "load":
                load_archive(model, args.archive, args.sha256)
            elif args.action == "pull":
                pull_image(model)
            elif args.action == "smoke":
                if not model.get("smoke"):
                    raise ValueError(
                        f"No automatic inference smoke test for {model['name']} yet."
                    )
                wait_for_server(args.address, args.wait_seconds)
                print(
                    json.dumps(smoke(model, args.address, args.device, args.timeout_ms))
                )
            else:
                options = vars(args).copy()
                for key in ("action", "model", "dry_run"):
                    options.pop(key)
                command = run_command(model, **options)
                if args.dry_run:
                    print(shlex.join(command))
                else:
                    # A failed provenance check after a registry pull must not
                    # leave an unchecked tag that a later run can execute.
                    verify_image(model, image_reference(model))
                    os.execvp(command[0], command)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"nahual-container: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
