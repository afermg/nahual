"""The release validator exercises BABY's actual HTTP protocol, not NNG."""

import importlib.util
import json
from pathlib import Path

import pytest
import requests


spec = importlib.util.spec_from_file_location(
    "validate_oci_local", Path(__file__).parents[1] / "scripts/validate-oci-local.py"
)
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


@pytest.mark.parametrize("bad", [None, "tiles", "labels", "count", "coords"])
def test_baby_http_smoke_checks_results_and_repeats(monkeypatch, bad):
    tile = {"cell_label": [1], "masks": [[[1, 2], [2, 3]]], "edgemasks": [[[1], [2]]]}
    if bad == "labels":
        tile["cell_label"] = [-1]
    elif bad == "count":
        tile["masks"] = []
    elif bad == "coords":
        tile["masks"] = [[[65], [1]]]
    posts = []

    def response(data):
        result = requests.Response()
        result.status_code = 200
        result._content = json.dumps(data).encode()
        return result

    def get(url, **kwargs):
        assert kwargs["timeout"] > 0
        if url.endswith("/models"):
            return response(["yeast-alcatras-brightfield-sCMOS-60x-1z"])
        if "/session/" in url:
            return response({"sessionid": "test"})
        if "/segment?sessionid=test" in url:
            return response([] if bad == "tiles" else [tile])
        return response({"baby": "test"})

    def post(url, **kwargs):
        assert kwargs["timeout"] > 0
        assert kwargs["params"] == {"sessionid": "test"}
        parts = dict(kwargs["files"])
        assert json.loads(parts["dims"][1]) == [1, 64, 64, 1]
        assert len(parts["img"][1]) == 64 * 64
        posts.append(url)
        return response({"status": "processing"})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    if bad:
        with pytest.raises(ValueError, match="BABY"):
            validator.baby_smoke("http://127.0.0.1:15555", 0)
        assert len(posts) == 1
    else:
        result = validator.baby_smoke("http://127.0.0.1:15555", 0)
        assert result["calls"][0]["cells"] == 1
        assert len(posts) == 2
