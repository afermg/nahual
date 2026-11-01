#!/usr/bin/env python3
"""Validate archive deployment in an existing, disposable non-Nix Linux VM.

The guest needs rootless Podman, python3-venv, and an SSH login. No GPU is
required. Archives and the wheel are copied, never the host Nix store. See
containers/README.md for invocation. Stops/removes only this run's containers.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", required=True, help="SSH user@host of disposable VM"
    )
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument(
        "--server-port",
        type=int,
        default=5555,
        help="Guest loopback port for this validation run",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=300,
        help="NNG readiness deadline for cold model starts",
    )
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--guest-models-dir", help="Existing guest checkpoint directory (for scDINO)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dinov2", "morphem", "openphenom", "subcell", "cellpose"],
    )
    args = parser.parse_args()
    if args.target.startswith("-"):
        parser.error("invalid SSH target")
    # Use the catalogue shipped in this source tree, not an older installed copy.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from nahual.containers import (
        file_sha256,
        get_model,
        image_reference,
        require_recipe,
    )

    catalogue = [get_model(name) for name in args.models]
    for model in catalogue:
        require_recipe(model)
        if not model.get("smoke"):
            parser.error(f"No automated smoke specification for {model['name']}")
        if model["smoke"].get("requires_models") and not args.guest_models_dir:
            parser.error(
                f"{model['name']} requires --guest-models-dir with its checkpoint"
            )
    ssh = [
        "ssh",
        "-p",
        str(args.port),
        "-i",
        str(args.identity),
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=30",
        args.target,
    ]

    def remote(command, timeout=1800, check=True):
        result = subprocess.run(
            ssh + [command],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if check and result.returncode:
            raise RuntimeError(
                f"Guest command failed ({result.returncode}): {command}\n"
                + result.stdout
                + result.stderr
            )
        return result

    def copy(path, destination):
        with path.open("rb") as stream:
            subprocess.run(
                ssh + [f"umask 077; dd of={shlex.quote(destination)} status=none"],
                stdin=stream,
                check=True,
                timeout=1800,
            )

    inventory = remote(
        "test ! -e /nix && ! command -v nix && "
        '. /etc/os-release && printf \'%s %s\\n\' "$NAME" "$VERSION_ID" && '
        "uname -m && systemd-detect-virt --vm && podman --version && "
        "podman info --format '{{.Host.Security.Rootless}}'"
    ).stdout
    if inventory.splitlines()[-1] != "true":
        raise RuntimeError("Guest Podman must be rootless")
    directory = remote(
        "mktemp -d /var/tmp/nahual-oci-validation.XXXXXXXX"
    ).stdout.strip()
    wheel_digest = file_sha256(args.wheel)
    copy(args.wheel, f"{directory}/{args.wheel.name}")
    guest_digest = remote(
        f"sha256sum {shlex.quote(directory + '/' + args.wheel.name)}"
    ).stdout.split()[0]
    if guest_digest != wheel_digest:
        raise RuntimeError(
            "Wheel changed during transfer; refusing an ambiguous test run."
        )
    remote(
        f"python3 -m venv {directory}/venv && "
        f"{directory}/venv/bin/pip install {shlex.quote(directory + '/' + args.wheel.name)}"
    )
    cli = f"{directory}/venv/bin/nahual-container"
    report = {
        "started": datetime.now(timezone.utc).isoformat(),
        "inventory": inventory,
        "guest_workdir": directory,
        "tests": [],
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    loaded = set()
    for model in catalogue:
        started = time.monotonic()
        name = model["name"]
        container = f"nahual-validation-{name}-{uuid.uuid4().hex[:8]}"
        record = {
            "model": name,
            "revision": model["revision"],
            "nahual_revision": model["nahual_revision"],
            "status": "fail",
        }
        try:
            image = image_reference(model)
            archive = args.artifacts / f"{model['image']}.tar.gz"
            if image not in loaded:
                digest = file_sha256(archive)
                record["archive_sha256"] = digest
                guest_archive = f"{directory}/{archive.name}"
                copy(archive, guest_archive)
                remote(f"{cli} load {name} {guest_archive} --sha256 {digest}")
                remote(f"rm -- {guest_archive}")
                loaded.add(image)
            ipc_dir = f"{directory}/{name}-ipc"
            remote(f"mkdir -m 700 {ipc_dir}")
            record["transports"] = {}
            record["logs"] = {}
            for transport in ("tcp", "ipc"):
                options = "" if transport == "tcp" else f" --ipc-dir {ipc_dir}"
                if model["smoke"].get("requires_models"):
                    options += " --models-dir " + shlex.quote(args.guest_models_dir)
                address = (
                    f"tcp://127.0.0.1:{args.server_port}"
                    if transport == "tcp"
                    else f"ipc://{ipc_dir}/server.ipc"
                )
                remote(
                    f"{cli} run {name} --detach --name {container} --port {args.server_port}{options}"
                )
                try:
                    time.sleep(2)
                    status = remote(
                        f"podman inspect --format '{{{{.State.Status}}}}' {container}"
                    ).stdout.strip()
                    if status != "running":
                        raise RuntimeError(f"Container exited before setup: {status}")
                    result = remote(
                        f"{cli} smoke {name} --address {address} --wait-seconds {args.wait_seconds}"
                    )
                    record["transports"][transport] = json.loads(
                        result.stdout.splitlines()[-1]
                    )
                    # Repeat setup on the same server, not just a fresh process.
                    repeated = remote(
                        f"{cli} smoke {name} --address {address} --wait-seconds {args.wait_seconds}"
                    )
                    record["transports"][transport + "_repeat"] = json.loads(
                        repeated.stdout.splitlines()[-1]
                    )
                finally:
                    logs = remote(f"podman logs {container}", check=False)
                    record["logs"][transport] = (logs.stdout + logs.stderr)[-8000:]
                    remote(f"podman rm -f {container}", check=False)
            record["status"] = "pass"
        except Exception as error:
            record["error"] = str(error)
        finally:
            remote(f"podman rm -f {container}", check=False)
            remote(f"podman volume rm {container}-cache", check=False)
            record["seconds"] = round(time.monotonic() - started, 2)
            report["tests"].append(record)
            args.results.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{name}: {record['status']}", flush=True)
    report["finished"] = datetime.now(timezone.utc).isoformat()
    report["wheel_sha256"] = wheel_digest
    args.results.write_text(json.dumps(report, indent=2) + "\n")
    return int(any(test["status"] != "pass" for test in report["tests"]))


if __name__ == "__main__":
    raise SystemExit(main())
