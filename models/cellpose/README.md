# Cellpose server

From the Nahual repository root, run the isolated, locked Cellpose 4.3 server:

```sh
uv run --project models/cellpose --locked python models/cellpose/server.py
```

Pass a different IPC or TCP address as the final argument if needed. Run
[`examples/cellpose.py`](../../examples/cellpose.py) from a Nahual client environment.
The first setup downloads the default `cpsam_v2` weights into `~/.cellpose/models`
(or `CELLPOSE_LOCAL_MODELS_PATH`). To keep using the original SAM checkpoint, pass
`{"setup_kwargs": {"pretrained_model": "cpsam"}}` to setup; this selects the old
weights, not the old inference implementation. A local checkpoint path also works.
CellposeDINO models require an additional upstream `dinov3` installation and are not
included in the locked environment.

Setup defaults to CUDA when available and otherwise uses CPU. Pass
`{"device": "cpu"}`, `{"device": "cuda:1"}`, or the legacy integer `{"device": 1}`
to select a device explicitly. `setup_kwargs` goes to `CellposeModel`, and
`execution_kwargs` goes to inference. For a 2D image, send `YX`, or specify
`channel_axis` in `execution_kwargs` for a multichannel image. For compatibility,
a three-dimensional input without `channel_axis` is treated as a `ZYX` stack.
Stacks use stitching by default; set `return_2d` to `False` in `execution_kwargs`
to keep the volume rather than max-projecting its labels. For a multichannel
stack, specify both `z_axis` and `channel_axis`.
