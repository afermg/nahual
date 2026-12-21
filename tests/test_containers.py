"""Deployment unit tests need neither Podman nor Nix; VM tests are separate."""

import json
from pathlib import Path
import re
import subprocess

import pytest

from nahual import containers as oci


def test_catalogue_is_ordered_pinned_and_honest():
    catalogue = oci.models()
    assert [m["name"] for m in catalogue[:5]] == [
        "dinov2",
        "morphem",
        "openphenom",
        "subcell",
        "cellpose",
    ]
    assert len({m["name"] for m in catalogue}) == len(catalogue)
    for model in catalogue:
        if model["status"] == "recipe":
            assert re.fullmatch(r"[a-f0-9]{40}", model["revision"])
            assert model["image"]
        else:
            with pytest.raises(ValueError, match=model["status"]):
                oci.run_command(model)


def test_rootless_defaults_do_not_expose_or_pull():
    command = oci.run_command(oci.get_model("cellpose"))
    assert command[:2] == ["podman", "run"]
    assert "--pull=never" in command
    assert "127.0.0.1:5555:5555" in command
    assert "--cap-drop=ALL" in command
    assert "--security-opt=no-new-privileges" in command
    assert "NVIDIA_VISIBLE_DEVICES=void" in command  # Never trigger legacy GPU hooks.
    assert "--privileged" not in command
    assert "--ipc=host" not in command
    assert "nix" not in command
    assert command[-1] == "tcp://0.0.0.0:5555"
    model = oci.get_model("cellpose")
    assert command[-2] == "default"
    assert command[-3] == oci.image_reference(model)
    assert command[-3].endswith(
        model["revision"] + "-" + model["nahual_revision"] + "-nix1"
    )
    assert command[-3].startswith("ghcr.io/afermg/nahual-")


@pytest.mark.parametrize("variant", ["morphem", "openphenom"])
def test_vit_variant_and_model_share_the_same_image(variant):
    model = oci.get_model(variant)
    other = oci.get_model("openphenom" if variant == "morphem" else "morphem")
    assert oci.image_reference(model) == oci.image_reference(other)
    assert oci.run_command(model)[-2:] == [variant, "tcp://0.0.0.0:5555"]


def test_gpu_is_explicit_and_uses_cdi():
    command = oci.run_command(oci.get_model("dinov2"), gpu="2", detach=True, port=6000)
    assert "--detach" in command
    assert "nvidia.com/gpu=2" in command
    assert "127.0.0.1:6000:5555" in command
    assert "--device" not in oci.run_command(oci.get_model("dinov2"))


def test_ipc_mounts_only_requested_directory(tmp_path):
    command = oci.run_command(oci.get_model("cellpose"), ipc_dir=tmp_path)
    assert f"{tmp_path}:/run/nahual:Z" in command
    assert command[-1] == "ipc:///run/nahual/server.ipc"
    assert "--publish" not in command
    assert not any("/dev/shm" in arg for arg in command)
    with pytest.raises(ValueError, match="NNG"):
        oci.run_command(oci.get_model("baby"), ipc_dir=tmp_path)


def test_http_server_retains_default_command():
    command = oci.run_command(oci.get_model("baby"), port=5101)
    assert "127.0.0.1:5101:5101" in command
    assert command[-1] == oci.image_reference(oci.get_model("baby"))


def test_models_directory_is_read_only(tmp_path):
    command = oci.run_command(oci.get_model("scdino"), models_dir=tmp_path)
    assert f"{tmp_path}:/models:ro,Z" in command


@pytest.mark.parametrize(
    "options",
    [
        {"port": 0},
        {"port": 65536},
        {"name": "--privileged"},
        {"name": "some container"},
        {"cache": "/host:/etc"},
        {"cache": "bad,option"},
        {"gpu": "all --privileged"},
        {"ipc_dir": Path("/does-not-exist")},
        {"models_dir": Path("/does-not-exist")},
    ],
)
def test_invalid_arguments_are_rejected(options):
    with pytest.raises(ValueError):
        oci.run_command(oci.get_model("cellpose"), **options)


def test_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        oci.get_model("not-a-model")


def test_load_checks_digest_before_invoking_podman(tmp_path, monkeypatch):
    archive = tmp_path / "image.tar.gz"
    archive.write_bytes(b"not an archive")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("Podman invoked")
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        oci.load_archive(oci.get_model("cellpose"), archive, "0" * 64)
    with pytest.raises(ValueError, match="64-character"):
        oci.load_archive(oci.get_model("cellpose"), archive, "broken")


@pytest.mark.parametrize("bad_label", [None, "revision", "source"])
def test_load_verifies_provenance_then_tags(tmp_path, monkeypatch, bad_label):
    model = oci.get_model("cellpose")
    archive = tmp_path / "image.tar.gz"
    archive.write_bytes(b"trusted test fixture")
    calls = []
    labels = {
        "org.opencontainers.image.revision": model["revision"],
        "org.opencontainers.image.source": f"https://github.com/{model['repository']}",
        "org.nahual.protocol.revision": model["nahual_revision"],
        "org.nahual.runtime": "nix-offline-v1",
    }
    if bad_label:
        labels[f"org.opencontainers.image.{bad_label}"] = (
            "unknown" if bad_label == "revision" else "wrong"
        )

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(labels))

    monkeypatch.setattr(subprocess, "run", run)
    if bad_label:
        with pytest.raises(ValueError, match="labels do not match"):
            oci.load_archive(model, archive, oci.file_sha256(archive))
        assert len(calls) == 2
    else:
        oci.load_archive(model, archive, oci.file_sha256(archive))
        assert calls[-1] == [
            "podman",
            "tag",
            "localhost/nahual/cellpose:local",
            oci.image_reference(model),
        ]
    assert all(command[0] == "podman" for command in calls)


def test_builder_uses_immutable_revision_and_exports_checksum(tmp_path, monkeypatch):
    source = tmp_path / "store-archive"
    source.write_bytes(b"example archive")
    model = oci.get_model("dinov2")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=str(source) + "\n")

    monkeypatch.setattr(subprocess, "run", run)
    output = tmp_path / "export" / "dinov2.tar.gz"
    oci.build_archive(model, output)
    assert calls[0][:2] == ["nix", "build"]
    assert calls[0][2].endswith("/oci#dinov2")
    assert "--no-write-lock-file" in calls[0]
    assert "--override-input" not in calls[0]
    assert output.read_bytes() == source.read_bytes()
    assert (
        output.with_suffix(".gz.sha256").read_text().startswith(oci.file_sha256(output))
    )
    with pytest.raises(ValueError, match="overwrite"):
        oci.build_archive(model, output)


def test_cli_dry_run_does_not_launch_engine(monkeypatch, capsys):
    monkeypatch.setattr(oci.os, "execvp", lambda *args: pytest.fail("launched engine"))
    assert oci.main(["run", "morphem", "--dry-run"]) == 0
    assert "morphem tcp://0.0.0.0:5555" in capsys.readouterr().out
    assert oci.main(["run", "stardist", "--dry-run"]) == 1
    assert "planned" in capsys.readouterr().err


def test_cli_list_json_contains_packaged_catalogue(capsys):
    assert oci.main(["list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == oci.models()


def test_missing_executable_returns_actionable_error(monkeypatch, capsys):
    def missing(*args):
        raise FileNotFoundError("podman not found")

    monkeypatch.setattr(oci.os, "execvp", missing)
    monkeypatch.setattr(oci, "verify_image", lambda *args: None)
    assert oci.main(["run", "cellpose"]) == 1
    assert "podman not found" in capsys.readouterr().err
