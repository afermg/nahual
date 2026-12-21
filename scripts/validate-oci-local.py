#!/usr/bin/env python3
"""Test already loaded/pulled images with rootless Podman (no host store mounts).

NNG models: TCP + IPC, repeated setup/inference. BABY: HTTP model loading and
repeated segmentation on one session. Only this run's containers/volumes are
removed. Report includes image IDs, logs, source pins, and explicit test scope.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nahual import containers as oci  # noqa: E402


def podman(*args, check=True):
    return subprocess.run(
        ["podman", *args], capture_output=True, text=True, check=check, timeout=1800
    )


def baby_smoke(address, wait_seconds):
    import numpy as np
    import requests

    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            response = requests.get(address, timeout=5)
            response.raise_for_status()
            version = response.json()["baby"]
            break
        except (requests.RequestException, KeyError, ValueError):
            if time.monotonic() >= deadline:
                raise TimeoutError("BABY HTTP server did not become ready")
            time.sleep(1)

    def get(path):
        response = requests.get(address + path, timeout=600)
        response.raise_for_status()
        return response.json()

    modelset = "yeast-alcatras-brightfield-sCMOS-60x-1z"
    if modelset not in get("/models"):
        raise ValueError(f"BABY did not advertise {modelset}")
    session = get(f"/session/{modelset}")["sessionid"]
    pixels = np.random.default_rng(42).integers(90, 160, (1, 64, 64, 1), dtype=np.uint8)
    reports = []
    for _ in range(2):
        response = requests.post(
            address + "/segment",
            params={"sessionid": session},
            files=[
                ("dims", ("", json.dumps(list(pixels.shape)))),
                ("bitdepth", ("", "8")),
                ("img", ("", pixels.tobytes(order="F"))),
                ("with_masks", ("", "true")),
                ("with_edgemasks", ("", "true")),
                ("refine_outlines", ("", "false")),
            ],
            timeout=600,
        )
        response.raise_for_status()
        result = get(f"/segment?sessionid={session}")
        if not isinstance(result, list) or len(result) != 1:
            raise ValueError("BABY did not return exactly one tile")
        tile = result[0]
        labels = tile["cell_label"]
        if not all(isinstance(label, int) and label > 0 for label in labels):
            raise ValueError("BABY returned invalid cell labels")
        for key in ("masks", "edgemasks"):
            if len(tile[key]) != len(labels):
                raise ValueError(f"BABY {key} count differs from cell_label count")
            for ys, xs in tile[key]:
                if len(ys) != len(xs):
                    raise ValueError("BABY returned mismatched mask coordinates")
                for coords in (ys, xs):
                    if not all(isinstance(c, int) and 1 <= c <= 64 for c in coords):
                        raise ValueError("BABY mask coordinates are outside the image")
        reports.append(
            {"tiles": len(result), "cells": len(labels), "keys": sorted(tile)}
        )
    return {
        "version": version,
        "modelset": modelset,
        "input_shape": list(pixels.shape),
        "calls": reports,
        "scope": "pretrained synthetic-input segmentation; not an accuracy test",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["dinov2", "morphem", "openphenom", "subcell", "cellpose", "baby"],
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--port", type=int, default=15555)
    parser.add_argument("--wait-seconds", type=int, default=300)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid --port")
    catalogue = [oci.get_model(name) for name in args.models]
    for model in catalogue:
        oci.require_recipe(model)
        if not model.get("smoke") and model["name"] != "baby":
            parser.error(f"No automated smoke test for {model['name']}")
    info = json.loads(podman("info", "--format", "json").stdout)
    if not info["host"]["security"]["rootless"]:
        parser.error("validation requires rootless Podman")
    report = {
        "started": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": info["host"]["os"],
            "arch": info["host"]["arch"],
            "rootless": True,
        },
        "podman": info["version"],
        "runtime": "nix-offline-v1",
        "tests": [],
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    for model in catalogue:
        started = time.monotonic()
        name = f"nahual-check-{model['name']}-{uuid.uuid4().hex[:8]}"
        record = {
            "model": model["name"],
            "image": oci.image_reference(model),
            "revision": model["revision"],
            "nahual_revision": model["nahual_revision"],
            "status": "fail",
            "transports": {},
            "logs": {},
        }
        try:
            oci.verify_image(model, record["image"])
            record["image_id"] = json.loads(
                podman("image", "inspect", record["image"]).stdout
            )[0]["Id"]
            with tempfile.TemporaryDirectory(prefix="nahual-ipc-") as directory:
                transports = ("http",) if model["name"] == "baby" else ("tcp", "ipc")
                for transport in transports:
                    command = oci.run_command(
                        model,
                        name=name,
                        port=args.port,
                        detach=True,
                        ipc_dir=Path(directory) if transport == "ipc" else None,
                    )
                    # Preserve failed containers until their logs have been saved.
                    command.remove("--rm")
                    command[2:2] = [
                        "--env",
                        "OMP_NUM_THREADS=2",
                        "--env",
                        "OPENBLAS_NUM_THREADS=2",
                        "--env",
                        "TF_NUM_INTRAOP_THREADS=2",
                        "--env",
                        "TF_NUM_INTEROP_THREADS=2",
                    ]
                    try:
                        subprocess.run(
                            command,
                            check=True,
                            capture_output=True,
                            text=True,
                            timeout=120,
                        )
                        time.sleep(2)
                        state = podman(
                            "inspect", "--format", "{{.State.Status}}", name
                        ).stdout.strip()
                        if state != "running":
                            raise RuntimeError(
                                f"Container exited before readiness: {state}"
                            )
                        if transport == "http":
                            record["transports"][transport] = baby_smoke(
                                f"http://127.0.0.1:{args.port}", args.wait_seconds
                            )
                        else:
                            address = (
                                f"ipc://{directory}/server.ipc"
                                if transport == "ipc"
                                else f"tcp://127.0.0.1:{args.port}"
                            )
                            oci.wait_for_server(address, args.wait_seconds)
                            record["transports"][transport] = [
                                oci.smoke(model, address, "cpu", 900000)
                                for _ in range(2)
                            ]
                    finally:
                        logs = podman("logs", name, check=False)
                        record["logs"][transport] = (logs.stdout + logs.stderr)[-12000:]
                        podman("rm", "-f", name, check=False)
            record["status"] = "pass"
        except Exception as error:
            record["error"] = str(error)
            if isinstance(error, subprocess.CalledProcessError):
                record["error"] += "\n" + (error.stderr or "")
        finally:
            podman("rm", "-f", name, check=False)
            podman("volume", "rm", name + "-cache", check=False)
            record["seconds"] = round(time.monotonic() - started, 2)
            report["tests"].append(record)
            args.results.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{model['name']}: {record['status']}", flush=True)
    report["finished"] = datetime.now(timezone.utc).isoformat()
    args.results.write_text(json.dumps(report, indent=2) + "\n")
    return int(any(record["status"] != "pass" for record in report["tests"]))


if __name__ == "__main__":
    raise SystemExit(main())
