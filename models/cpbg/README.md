# CP-BG-Bench on Nahual

One Linux x86-64 `uv` environment serves all 36 [fine-tuned exports](https://huggingface.co/datasets/cp-bg-bench-anon/reproducibility). Select one model or send a batch once to up to three encoders for the **same dataset and view**. This does not create a new dataset or require the training stack.

## Start the server

```bash
cd models/cpbg
uv sync --locked --python 3.12
uv run --locked python prepare.py --list
uv run --locked python prepare.py 01_JUMP_DINO_ECFP4_C 05_JUMP_OpenPhenom_ECFP4_C 09_JUMP_SubCell_ECFP4_C
uv run --locked python server.py ipc:///tmp/cpbg.ipc --device cpu
```

For existing exports, run `prepare.py` **without IDs** once to stage code only, then pass `--root /path/to/revision` to `server.py`. The root contains `<config_id>/exports/imgenc_finetuned.{json,pth}`. The default is `weights/`. Use `--device cuda:0` on an allocated GPU. The server does not fetch anything; call `setup` again to switch models. Use one server per independent client workflow because setup changes the active models for the entire socket.

## Client

```python
from nahual.process import Client

with Client("ipc:///tmp/cpbg.ipc", timeout_ms=180_000) as client:
    info = client.setup({
        "model": ["01_JUMP_DINO_ECFP4_C", "05_JUMP_OpenPhenom_ECFP4_C", "09_JUMP_SubCell_ECFP4_C"],
        "channels": ["DNA", "ER", "RNA", "AGP", "Mito"],
    })
    vectors = client.process(crops, shared_memory=True)
    by_model = {item["model"]: vectors[:, item["start"]:item["stop"]] for item in info["models"]}
```

`model` also accepts a single ID string. Supply `crops` as `(N, C, 224, 224)` or `(N, C, 1, 224, 224)` uint8 or finite floats in [0, 1]. Declare channels in **your input order**. The server reorders them by name:

- JUMP: DNA, AGP, ER, Mito, RNA.
- Rxrx1 and Rxrx3C: DNA, ER, AGP_actin, RNA, Mito, AGP_membrane. All six inputs are required.

### Crop views

Upstream uses segmentation masks to select the same cells for all four views. **Cell selection is distinct from pixel masking**: `C` and `CD` retain surrounding pixels, while `S` and `SD` mask pixels outside the target regions. `CD` and `SD` also include density patches.

Use prepared, centered cell crops from the requested view: raw (`C`), segmented (`S`), or the corresponding density-augmented input (`CD`, `SD`). The wrapper cannot infer the view from pixels, segment fields, synthesize density patches, or pool wells. Follow the [upstream paired-view pipeline](https://github.com/cp-bg-bench-anon/cp-bg-bench/tree/2c763bc8bd3a05addce29ab993ed500a5a2bdaf3/data) for these inputs. Reuse a batch only for models expecting that same view.

Like upstream `model/scripts/embed_to_anndata.py`, inference scales uint8 to [0, 1], resizes to the sidecar size with antialiasing and L2-normalizes each 128-dimensional output. Blocks are concatenated in requested order, not averaged. Keep blocks separate for individual model comparisons. These are cell vectors, not the supplied 50-dimensional well PCA or Harmony results.

## Reproducibility

`exports.csv` pins both files for every ID at dataset revision `8cb758dcad01183625bdc07857aaf4601d063c14` (CC BY-NC-SA 4.0; see the dataset card and backbone terms). No weights are included. `prepare.py` verifies pinned inference sources from [CP-BG-Bench](https://github.com/cp-bg-bench-anon/cp-bg-bench) and [OpenPhenom](https://huggingface.co/recursionpharma/OpenPhenom) before staging them in `_runtime/`. It excludes training imports and bypasses base checkpoint downloads for OpenPhenom and SubCell. DINOv3 uses the matching local timm architecture. The complete state dict, including LoRA and head, is loaded strictly with `weights_only=True`; legacy `.pt` files are never used.

Run `uv run --locked python checks.py` for offline input tests. Run `uv run --locked python smoke.py --root /path/to/revision` for CPU IPC tests against staged models, or add `--all` to require every checkpoint. Smoke tests use synthetic inputs to test shapes, channel reordering, block norms, shared memory, and switching. They do not evaluate benchmark scores.
