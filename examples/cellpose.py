# /usr/bin/env python
"""
From the Nahual repository root, start the server with:
`uv run --project models/cellpose --locked python models/cellpose/server.py`
"""

import numpy

from nahual.process import dispatch_setup_process

setup, process = dispatch_setup_process("cellpose")
address = "ipc:///tmp/cellpose.ipc"

# %%Load models server-side
response = setup({}, address=address, timeout_ms=300_000)
print(response)

# %% Define custom data
tile_size = 128
data = numpy.random.default_rng(42).random((tile_size, tile_size), dtype=numpy.float32)
result = process(data, address=address, timeout_ms=300_000)
print(f"Shape: {result.shape}, Max: {result.max()}")
