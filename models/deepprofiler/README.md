# DeepProfiler — Cell Painting CNN v1

This Nahual server wraps the upstream [DeepProfiler v0.5.1](https://github.com/cytomining/DeepProfiler/tree/eb3ac970c5f527c7ffff2b3db9964e7361ba46b0) EfficientNet-B0 and the authors’ [Zenodo checkpoint](https://doi.org/10.5281/zenodo.7114558). It emits `pool5` (1,280 `float32` features per segmented nucleus). It is not the separate ImageNet ResNet50V2 wrapper.

**Channel order: DNA, RNA, ER, AGP, Mito.** The authors’ [training](https://github.com/broadinstitute/DeepProfilerExperiments/blob/bf5eaa05f9e772ca4abc7b4629b10c5bedc5dba1/resources/config/cell_painting_cnn_training.json) and [checkpoint profiling](https://github.com/broadinstitute/DeepProfilerExperiments/blob/bf5eaa05f9e772ca4abc7b4629b10c5bedc5dba1/resources/config/cell_painting_cnn_profiling_example.json) configs both put RNA before ER; the v0.5.1 README and integration fixture reverse them. The HDF5 confirms the five-channel stem, `pool5`, and a 490-class head, but stores no stain names. The old experiments used other layers for some benchmarks; this wrapper specifically uses the requested v0.5.1 `pool5` output. Do not send images in metadata column order without reordering by stain name.

Download `Cell_Painting_CNN_v1.hdf5` from Zenodo. The server requires its SHA-256 `87b756f579336d606fd3d387b04bd2d422f9d410e5635a5d6b2cda7615833e73` (publisher MD5 `b36679578418ec7f856390e857213214`) and checks every backbone layer is present with the expected shapes. No weights are bundled or downloaded by the server. Classifier outputs do not enter the embedding.

## Start and call

On Linux x86-64, from the repo root, with `uv` and CPython 3.11.13:

```sh
socket_dir=$(mktemp -d)
CUDA_VISIBLE_DEVICES=-1 uv run --project models/deepprofiler --locked --python 3.11.13 \
  python models/deepprofiler/server.py "ipc://$socket_dir/model.ipc" \
  --weights /path/to/Cell_Painting_CNN_v1.hdf5
```

For CUDA, add `--extra cuda` to the `uv run` options, expose exactly one GPU (prefer its physical UUID) via `CUDA_VISIBLE_DEVICES`, and select `device="cuda"` during setup. The host needs an NVIDIA driver that supports CUDA 12.2; expose its `libcuda.so` and the locked `site-packages/nvidia/*/lib` directories if the host does not find them automatically. On Oppy the driver directory is `/run/opengl-driver/lib`. CUDA never falls back to CPU; activations are float32, with TensorFloat-32 disabled, a growing allocator capped at 15% of device memory, and at most 64 crops per inference batch (default 16).

Use `dispatch_setup_process("deepprofiler-cpcnn-v1")` with the private endpoint. Setup requires `{"channels": ["DNA", "RNA", "ER", "AGP", "Mito"]}` and accepts `mode`, `device`, `batch_size`, and `threads`. Process accepts:

- `mode="site-labels"`: one `uint16` CYX tensor containing the five original stains and a sixth **nucleus instance-label** plane. The sixth plane is not an inference channel. Background is zero; each positive label yields one crop centered on the label's arithmetic pixel centroid. Rows follow increasing label ID. A truly empty mask returns `(0, 1280)`; a missing mask is not an empty mask.
- `mode="crops"` (default): `(N, 5, 128, 128)` already-extracted nucleus-centered pixel crops. The caller must extract physical crops, not resize fields or fill missing stains. The Python `Encoder.profile_site(image, centers)` is available if only verified centroid coordinates exist (HWC intensities, `(x, y)` zero-based pixel coordinates).

`profile_site` uses upstream `prepare_boxes` and `crop_graph`: dip into the field at ±64 pixels, divide box corners by the field dimensions as upstream does, bilinearly sample 128 × 128 and apply upstream zero extrapolation at image boundaries. Each crop/stain is min–max normalized over YX with the Keras epsilon. No object mask is multiplied into the crop; no external clipping, scaling, illumination correction, or field resizing is applied. Shape and stain identity must be established before calling the server.

## Overlap site loading with inference

Use `prefetch_sites` on the client to overlap verified image reads with GPU work.
Pass a replayable sequence of rows for one partition, not a one-shot iterator.
The reader returns results and raises read errors in input order. Keep inference,
mask decisions, pooling and writes on the caller thread.

```python
from models.deepprofiler.prefetch import prefetch_sites

with prefetch_sites(rows, read_verified_site, depth=8) as take:
    for row in rows:
        image, proof = take(row)
        process_site(row, image, proof)
```

Use thread-safe readers only. For mixed inputs, pass a `can_prefetch` predicate
that returns `False` for thread-bound readers such as SQLite connections. Use
a separate executor for any nested channel reads to avoid pool starvation.
Budget memory for up to `depth` pending images plus the current image per worker.

In a 64-site loading benchmark, eight concurrent sites with a separate pool of
40 channel threads took 3.33–3.34 s versus 14.21 s serially. Decoded pixel
hashes, shapes, dtypes and input proofs matched. Twelve sites did not improve
on eight. This measures loading and verification, not end-to-end GPU throughput.
The helper is opt-in; it does not change running servers or checkpoint contracts.

## Verification

Run `smoke.py` under the locked runtime using a checkout of the pinned upstream revision and the local checkpoint. It compares the wrapper to upstream `Profile` on the real cpg0000 BR00116991/A01/1 fixture with 109 CellProfiler nucleus centers, in the verified training stain order. It checks crop arrays, all embeddings, empty-mask behavior, and the Nahual IPC path.

```sh
CUDA_VISIBLE_DEVICES=-1 uv run --project models/deepprofiler --locked --python 3.11.13 \
  python models/deepprofiler/smoke.py /path/to/DeepProfiler /path/to/Cell_Painting_CNN_v1.hdf5
```
