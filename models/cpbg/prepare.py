"""Stage the inference-only sources and optionally selected CP-BG-Bench exports."""

import argparse
import csv
import hashlib
from pathlib import Path
import tempfile

import requests

HERE = Path(__file__).resolve().parent
DATASET = "cp-bg-bench-anon/reproducibility"
REVISION = "8cb758dcad01183625bdc07857aaf4601d063c14"
UPSTREAM = "2c763bc8bd3a05addce29ab993ed500a5a2bdaf3"
OPENPHENOM = "0f92333685f6e9f031b804c70fe246f9b05ae90d"
RUNTIME = HERE / "_runtime"
STEM = "exports/imgenc_finetuned"
with (HERE / "exports.csv").open() as stream:
    EXPORTS = {row["model"]: row for row in csv.DictReader(stream)}


def checked(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def sources(url, names, expected):
    files = {}
    for name in names:
        response = requests.get(f"{url}/{name}", timeout=60)
        response.raise_for_status()
        files[name] = response.content
    if hashlib.sha256(b"".join(files.values())).hexdigest() != expected:
        raise ValueError(f"Unexpected source files from {url}")
    return files


def prepare_runtime():
    if RUNTIME.is_dir():
        return
    upstream = sources(
        f"https://raw.githubusercontent.com/cp-bg-bench-anon/cp-bg-bench/{UPSTREAM}/model/src/cp_bg_bench_model",
        [
            "_heads.py",
            "_logging.py",
            "_utils.py",
            "lora.py",
            "encoders/image_encoders.py",
            "encoders/_subcell_loader.py",
            "encoders/_subcell_vit.py",
        ],
        "a3c1fe3bf1d64ca4b470e2a4d9a17aa1940226750edbebe399521e7182b991d9",
    )
    phenom = sources(
        f"https://huggingface.co/recursionpharma/OpenPhenom/resolve/{OPENPHENOM}",
        [
            "config.json",
            "huggingface_mae.py",
            "loss.py",
            "mae_modules.py",
            "mae_utils.py",
            "masking.py",
            "normalizer.py",
            "vit.py",
        ],
        "f32903e3479cc6a7a30af9bcb54284b844a95eabc62f8c801497185beae5afb2",
    )
    upstream["encoders/image_encoders.py"] = upstream[
        "encoders/image_encoders.py"
    ].replace(
        b"self.trunk = AutoModel.from_pretrained(cfg.hf_model, trust_remote_code=True)",
        b"from openphenom.huggingface_mae import MAEModel, MAEConfig\n"
        b"        self.trunk = MAEModel(MAEConfig.from_json_file(cfg.hf_model))",
    )
    loader = "encoders/_subcell_loader.py"
    upstream[loader] = upstream[loader].split(b"    url, expected_hash = _resolve(")[
        0
    ] + (b"    return ViTPoolClassifier(_MODEL_CONFIGS[variant]), SUBCELL_BASE_DIM\n")
    with tempfile.TemporaryDirectory(dir=HERE) as temporary:
        stage = Path(temporary)
        for package, files in [("cp_bg_bench_model", upstream), ("openphenom", phenom)]:
            for name, content in files.items():
                path = stage / package / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        stage.rename(RUNTIME)


def fetch(root, model):
    for extension, field in [("json", "config_sha256"), ("pth", "weights_sha256")]:
        name = f"{model}/{STEM}.{extension}"
        path = root / name
        if path.exists():
            checked(path, EXPORTS[model][field])
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            pending = Path(temporary) / path.name
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with pending.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
            path.hardlink_to(checked(pending, EXPORTS[model][field]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--root", type=Path, default=HERE / "weights")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if args.list:
        print("\n".join(EXPORTS))
        return
    for model in args.models:
        if model not in EXPORTS:
            parser.error(f"Unknown model {model!r}; see --list")
    prepare_runtime()
    for model in args.models:
        fetch(args.root, model)


if __name__ == "__main__":
    main()
