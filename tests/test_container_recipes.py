"""Packaged recipes stay aligned with the public deployment catalogue."""

from importlib.resources import files
import json
import subprocess

import numpy as np
import pytest

from nahual import containers as oci
from nahual import process


def test_bundled_lock_pins_match_catalogue():
    lock = json.loads(files("nahual").joinpath("oci/flake.lock").read_text())
    for model in oci.models():
        if model["status"] != "recipe":
            continue
        node = lock["nodes"][model["image"]]
        assert node["locked"]["rev"] == model["revision"]
        assert (
            node["locked"]["owner"] + "/" + node["locked"]["repo"]
            == model["repository"]
        )
        if model.get("protocol", "nng") == "nng":
            protocol = lock["nodes"][node["inputs"]["nahual-flake"]]
            assert protocol["locked"]["rev"] == model["nahual_revision"]


def test_image_does_not_implicitly_activate_legacy_gpu_hooks():
    recipe = files("nahual").joinpath("oci/image.nix").read_text()
    assert "NVIDIA_VISIBLE_DEVICES=void" in recipe
    assert "NVIDIA_VISIBLE_DEVICES=all" not in recipe


def test_images_use_nix_offline_with_a_registered_store():
    recipe = files("nahual").joinpath("oci/image.nix").read_text()
    assert "includeNixDB = true;" in recipe
    assert "pkgs.nix" in recipe
    assert "nix run --offline --no-write-lock-file" in recipe
    assert '"path:${runtimeFlake}#$app"' in recipe
    assert 'writeTextDir "flake.nix"' in recipe
    # JSON is not a Nix expression; the generated flake must decode it. The
    # store path must be direct, not a root-filesystem symlink outside the flake.
    assert "builtins.fromJSON" in recipe
    assert "builtins.toJSON" in recipe
    assert '"org.nahual.runtime" = "nix-offline-v1"' in recipe


def test_baby_uses_a_pinned_nix_managed_tensorflow_wheel():
    recipe = files("nahual").joinpath("oci/baby.nix").read_text()
    assert 'version = "2.13.0";' in recipe
    assert "tensorflow-bin.override" in recipe
    assert (
        'sha256 = "19ee67901702b26787ad685cca65730c163c101c0c2f238a2584d714e0fa8c25"'
        in recipe
    )
    assert "upstream.packages.${system}.baby.override" in recipe
    assert 'program = "${baby}/bin/baby-phone"' in recipe


def test_unidino_does_not_download_restricted_weights():
    model = oci.get_model("unidino")
    assert model["smoke"]["setup"]["pretrained"] is False
    assert model["smoke"]["weights"] == "random initialization"
    recipe = files("nahual").joinpath("oci/flake.nix").read_text()
    assert "default = upstream.apps.${system}.default;" in recipe
    assert "CC BY-NC-ND" in model["note"]


@pytest.mark.parametrize(
    "name, output", [("charm", "charm"), ("morphem", "vit"), ("openphenom", "vit")]
)
def test_bundled_build_uses_packaged_locked_flake(tmp_path, monkeypatch, name, output):
    archive = tmp_path / "store-archive"
    archive.write_bytes(b"example")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=str(archive))

    monkeypatch.setattr(subprocess, "run", run)
    oci.build_archive(oci.get_model(name), tmp_path / "export.tar.gz")
    assert calls[0][2].endswith(f"/oci#{output}")
    assert calls[0][2].startswith("path:")
    assert "--no-write-lock-file" in calls[0]
    assert "--override-input" not in calls[0]


@pytest.mark.parametrize("protocol", [None, "wrong"])
def test_bundled_load_checks_protocol_label(tmp_path, monkeypatch, protocol):
    model = oci.get_model("charm")
    archive = tmp_path / "archive"
    archive.write_bytes(b"example")
    labels = {
        "org.opencontainers.image.revision": model["revision"],
        "org.opencontainers.image.source": f"https://github.com/{model['repository']}",
        "org.nahual.protocol.revision": protocol,
    }
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(labels))

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="protocol label"):
        oci.load_archive(model, archive, oci.file_sha256(archive))
    assert len(calls) == 2  # Must never tag the mismatched archive.


@pytest.mark.parametrize("name", ["cellpose", "unidino", "charm"])
def test_smoke_invokes_setup_process_with_explicit_scope(monkeypatch, name):
    model = oci.get_model(name)
    calls = []
    dtype = "int32" if model["smoke"].get("integer") else "float32"

    def setup(parameters, **options):
        calls.append((parameters, options))
        return {"ok": True, "load": {"loaded": False}}

    def infer(pixels, **options):
        assert list(pixels.shape) == model["smoke"]["input_shape"]
        assert pixels.dtype == np.float32
        assert options == calls[0][1]
        return np.zeros(model["smoke"]["output_shape"], dtype=dtype)

    monkeypatch.setattr(process, "dispatch_setup_process", lambda name: (setup, infer))
    report = oci.smoke(model, "ipc:///tmp/test", "cpu", 1000)
    assert report["finite"] is True
    assert calls[0][1] == {"address": "ipc:///tmp/test", "timeout_ms": 1000}
    if name == "charm":
        assert "device" not in calls[0][0]
    elif name == "unidino":
        assert calls[0][0]["pretrained"] is False
        assert report["weights"] == "random initialization"


@pytest.mark.parametrize("info", [{}, {"load": {"loaded": True}}])
def test_smoke_rejects_unexpected_weight_scope(monkeypatch, info):
    monkeypatch.setattr(
        process,
        "dispatch_setup_process",
        lambda name: (
            lambda *a, **kw: info,
            lambda *a, **kw: pytest.fail(
                "inference must not run after failed setup validation"
            ),
        ),
    )
    with pytest.raises(ValueError, match="Setup"):
        oci.smoke(oci.get_model("unidino"), "tcp://127.0.0.1:5555", "cpu", 1000)


@pytest.mark.parametrize("bad", ["shape", "nan", "dtype"])
def test_smoke_rejects_incorrect_results(monkeypatch, bad):
    model = oci.get_model("cellpose")
    result = np.zeros((128, 128), dtype="float32" if bad != "shape" else "int32")
    if bad == "shape":
        result = result[:1]
    elif bad == "nan":
        result[0, 0] = np.nan
    monkeypatch.setattr(
        process,
        "dispatch_setup_process",
        lambda name: (lambda *a, **kw: {}, lambda *a, **kw: result),
    )
    with pytest.raises(ValueError):
        oci.smoke(model, "tcp://127.0.0.1:5555", "cpu", 1000)
