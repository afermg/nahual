# PhenoProfiler

This Nahual server wraps the [upstream PhenoProfiler image encoder and projection
head](https://github.com/QSong-github/PhenoProfiler) for field-level Cell Painting
embeddings. It returns one `float32` vector of length 672 per field. It does not
run the classifier or the separate phenotype correction step.

Download the authors' trained checkpoint `PhenoProfiler.pt` from
[Synapse](https://www.synapse.org/Synapse:syn64427340) or `best.pt` from their
[Google Drive folder](https://drive.google.com/drive/folders/1Z58cPewzSNLNKJii2OEip6IopouL_Rdd).
Weights are not redistributed or fetched automatically. Use a trusted local copy.
The Google Drive `best.pt` used for validation has SHA-256
`e489a4af38b82a7db1d95f637f0febf086982483b0c429ecdf9f4840c9d24143`.

From the Nahual repository root on Linux:

```bash
nix run .#phenoprofiler -- --weights /path/to/PhenoProfiler.pt
```

For NVIDIA CUDA on `x86_64-linux`, use `.#phenoprofiler-cuda` instead. Use
`CUDA_VISIBLE_DEVICES` to isolate a GPU, or pass `{"device": "cuda:0"}` to
Nahual setup. An empty setup dict selects `cuda:0` if available, otherwise CPU.
The server defaults to `ipc:///tmp/phenoprofiler.ipc`; pass an alternative
address as a positional argument. Use an endpoint accessible only to trusted clients.

Call `process` with an `NCYX` or singleton-Z `NCZYX` batch in **DNA, ER, RNA, AGP,
Mito** order. Reorder by channel metadata before sending a batch. The wrapper
applies the upstream notebook's per-channel anti-aliased resize to 448 × 448;
unsigned integers are scaled by their dtype's range. Float inputs must already
be finite and in `[0, 1]`. No percentile clipping or batch normalization is
applied to the images or returned profiles.

Run the [client example](../../examples/phenoprofiler.py) with Nahual installed,
or build `.#checks.x86_64-linux.phenoprofiler` for an offline IPC check with
synthetic weights.
