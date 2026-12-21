"""GHCR pulls use explicit versioned names and the same provenance checks as load."""

import json
import subprocess

import pytest

from nahual import containers as oci


@pytest.mark.parametrize(
    "bad_label", [None, "source", "revision", "protocol", "runtime"]
)
def test_pull_checks_provenance(monkeypatch, bad_label):
    model = oci.get_model("cellpose")
    reference = oci.image_reference(model)
    labels = {
        "org.opencontainers.image.source": f"https://github.com/{model['repository']}",
        "org.opencontainers.image.revision": model["revision"],
        "org.nahual.protocol.revision": model["nahual_revision"],
        "org.nahual.runtime": "nix-offline-v1",
    }
    keys = {
        "source": "org.opencontainers.image.source",
        "revision": "org.opencontainers.image.revision",
        "protocol": "org.nahual.protocol.revision",
        "runtime": "org.nahual.runtime",
    }
    if bad_label:
        labels[keys[bad_label]] = "wrong"
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(labels))

    monkeypatch.setattr(subprocess, "run", run)
    if bad_label:
        with pytest.raises(ValueError):
            oci.pull_image(model)
    else:
        oci.pull_image(model)
    assert calls[0] == ["podman", "pull", reference]
    assert calls[1][-1] == reference
    assert len(calls) == 2


def test_baby_does_not_claim_nahual_protocol(monkeypatch):
    model = oci.get_model("baby")
    labels = {
        "org.opencontainers.image.source": f"https://github.com/{model['repository']}",
        "org.opencontainers.image.revision": model["revision"],
        "org.nahual.runtime": "nix-offline-v1",
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kw: subprocess.CompletedProcess(
            command, 0, stdout=json.dumps(labels)
        ),
    )
    oci.pull_image(model)


def test_planned_images_cannot_be_pulled(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("engine invoked")
    )
    with pytest.raises(ValueError, match="planned"):
        oci.pull_image(oci.get_model("stardist"))


def test_run_rejects_an_unchecked_registry_tag(monkeypatch, capsys):
    def reject(*args):
        raise ValueError("Image does not use the expected offline Nix runtime.")

    monkeypatch.setattr(oci, "verify_image", reject)
    monkeypatch.setattr(oci.os, "execvp", lambda *args: pytest.fail("launched engine"))
    assert oci.main(["run", "cellpose"]) == 1
    assert "offline Nix runtime" in capsys.readouterr().err


def test_cli_pull(monkeypatch):
    calls = []
    monkeypatch.setattr(oci, "pull_image", lambda model: calls.append(model["name"]))
    assert oci.main(["pull", "cellpose"]) == 0
    assert calls == ["cellpose"]
