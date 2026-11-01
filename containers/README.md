# Podman / OCI deployment (without Nix on the user's machine)

Nahual can serve isolated model environments using **rootless Podman on
x86-64 Linux**. Images contain their complete runtime, including their private
`/nix/store`; **the host needs neither Nix nor a mounted Nix store**. The client
uses exactly the existing `dispatch_setup_process` API.

This is archive-based distribution, not a published image registry. No
`ghcr.io/...` images are implied. Obtain an archive **and its trusted SHA-256**
from your builder, or use a Nix-equipped build machine as described below.
Nix-built archives use the Docker archive format supported by Podman's OCI
runtime. Docker compatibility is not newly validated by this change.

## Non-Nix quick start

Install Podman using your distribution's package manager. Set up rootless
Podman (including subordinate UID/GID mappings); `podman info` should report
`rootless: true`. Install this branch's wheel in a normal Python environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install /path/to/nahual-0.0.11-py3-none-any.whl
nahual-container list

# Substitute the digest supplied by your trusted builder, not a guessed value.
nahual-container load cellpose cellpose.tar.gz --sha256 "$TRUSTED_SHA256"
nahual-container run cellpose --detach
nahual-container smoke cellpose
podman logs nahual-cellpose
podman stop nahual-cellpose
```

`python -m nahual.containers` is equivalent to `nahual-container`. The executable
is new in this branch; an older PyPI installation does not contain it.

Runtime commands never invoke Nix. `load` verifies the entire archive checksum,
checks the upstream model's source/revision labels, and creates a local tag
containing **both** the full model and Nahual protocol revisions. `run` uses
`--pull=never` and does not silently fall back to a registry, a build, or Nix.
OCI labels are descriptive, **not signatures**: use a trusted checksum channel.
All NNG image recipes also include and check a protocol revision label. BABY
uses its separate HTTP protocol and does not carry a Nahual server revision
label.

The default is CPU: without an explicit `--gpu`, no GPU device is passed into
the container. Ports are bound **only to `127.0.0.1`**; servers have no
authentication and must not be exposed to untrusted networks. Containers drop
all Linux capabilities and use `no-new-privileges`; no privileged mode, host
network, host IPC namespace, or host Nix mount is necessary.

## JUMP-lite first, then the remaining tools

The packaged catalogue is ordered rather than alphabetical. Start with:

| Model | Archive | Example smoke output |
|---|---|---|
| DINOv2 | `dinov2.tar.gz` | `(1, 384)` pretrained ViT-S/14 |
| MorphEM | `vit.tar.gz` | `(1, 768)` for two channels |
| OpenPhenom | **same** `vit.tar.gz` | `(1, 384)` for five channels |
| SubCell | `subcell.tar.gz` | `(1, 1536)` |
| Cellpose | `cellpose.tar.gz` | `(128, 128)` integer labels |
| uniDINO | `unidino.tar.gz` | `(1, 768)` for two channels; **untrained** smoke only |
| WND-CHARM | `charm.tar.gz` | `(1, 10)` for two channels, Pixel Intensity Statistics |

To select a ViT variant, run `nahual-container run morphem` or
`nahual-container run openphenom`. They share an image but have separate
container/cache names. Their output dimension depends on channel count.

`list` reports **recipe**, **blocked**, or **planned**, not a blanket claim that
all models were retested. Other pinned recipes are scDINO, DINOv3, ChannelSFormer, DeepProfiler,
InstanSeg, EmbedSeg, MegaSeg, Trackastra, and BABY. Inspect `list --json` for
exact commits and notes. Earlier ChannelSFormer/DeepProfiler/MegaSeg builds
stopped at cache HTTP 522 errors, not demonstrated dependency incompatibilities;
they have recipes here but require fresh build/inference validation. CellSAM, StarDist,
micro-sam, Spotiflow, Ultrack, BioImageIO, and CellWhisperer remain pending in
this catalogue. The launcher refuses blocked/planned entries.

For scDINO and other separately supplied checkpoints:

```bash
nahual-container run scdino --models-dir "$PWD/checkpoints" --detach
# In setup(), use /models/<filename> as the server-side weights path.
```

The mount is read-only. Model files must already be readable by the invoking
user. **uniDINO's official weights are CC BY-NC-ND 4.0**, separately from its
code: the image excludes them and the automatic smoke test explicitly uses
`pretrained=False`. Opt into `setup({"pretrained": True, ...})` or mount your
own licensed checkpoint only after checking that license. Its untrained smoke
test validates packaging and transport, not pretrained feature quality.

BABY is an HTTP server, unlike the other NNG tools. Launch it with
`nahual-container run baby --port 5101`; use the BABY client, not
`dispatch_setup_process` or the automated NNG smoke command.

## Existing Python clients

```python
import numpy as np
from nahual.process import dispatch_setup_process

setup, process = dispatch_setup_process("dinov2")
address = "tcp://127.0.0.1:5555"
setup({"repo_or_dir": "facebookresearch/dinov2",
       "model_name": "dinov2_vits14", "pretrained": True, "device": "cpu"},
      address=address)
y = process(np.random.default_rng(42).random((1, 3, 1, 28, 28), dtype=np.float32),
            address=address)
assert y.shape == (1, 384)
```

Use `--port 5556` for a second TCP server and change the client address to
`tcp://127.0.0.1:5556`. `--dry-run` prints the exact, shell-quoted invocation.
A successful detached start is not readiness. `smoke` waits up to 120 seconds
for a real NNG handshake (not just Podman's TCP forwarder), **without sending
a model request**, then performs setup and inference. Override with
`--wait-seconds 300` for slow cold starts. It fails on incorrect/non-finite
results or unexpected checkpoint metadata. Initial setup may download weights
and needs outbound HTTPS access.

## Local Unix sockets

```bash
mkdir -m 700 "$PWD/sockets"
nahual-container run cellpose --ipc-dir "$PWD/sockets" --detach
nahual-container smoke cellpose --address "ipc://$PWD/sockets/server.ipc"
```

Only the explicitly requested socket directory is shared, not all of `/tmp`.
The client endpoint is the **host** path; the server sees
`ipc:///run/nahual/server.ipc`. No TCP port is published in this mode. The
`:Z` bind-mount suffix sets a private SELinux label; do not share this directory
between simultaneous containers. Use one private directory per server.

**Do not use `shared_memory=True` across these containers.** Sharing a socket
is not sharing `/dev/shm`, and rootless user namespaces have different UIDs.
The default serialized NumPy NNG path works without host IPC or wider mounts.
On macOS/Windows, Podman itself runs in a VM: host Unix sockets cannot simply
be mounted this way; host-client/macOS/Windows support is not validated here.

## GPU opt-in

With NVIDIA Container Toolkit and a host-generated CDI spec installed:

```bash
nahual-container run cellpose --gpu 0 --detach
# Or --gpu GPU-<uuid>; bare --gpu selects all available CDI GPUs.
# Select device='cuda:0' in the model's setup call.
```

This uses `--device nvidia.com/gpu=0`, not a bundled driver or privileged mode.
The launcher also sets `NVIDIA_VISIBLE_DEVICES=void` to avoid accidental GPU
injection by legacy NVIDIA OCI hooks; CDI, rather than that environment
variable, selects the requested devices.
CUDA compatibility depends on the host driver and the pinned model runtime.
On SELinux hosts, follow NVIDIA/Podman's device-label policy guidance; do not
blindly disable host security. CPU inference in a clean VM does **not** validate
GPU passthrough, CUDA, or SELinux behavior.

## Caches and lifecycle

Allow several GB per neural-model archive, more space for expanded images,
and additional space for downloaded checkpoints. These reuse the existing
isolated CUDA-capable runtimes rather than promising minimal CPU-only images.

Each server uses a persistent named volume, `nahual-<model>-cache`, mounted at
`/tmp/nahual` (the image's HOME and working directory). Override with
`--cache my-volume`. This keeps model downloads off the image and survives
container removal. Use `--name other-name` for independent servers and caches.
`--rm` removes stopped containers, **not** their cache volume.

```bash
podman stop nahual-cellpose
podman volume rm nahual-cellpose-cache  # Explicitly discard downloaded weights.
```

Images may contain non-free dependencies; model/checkpoint licenses remain
those of their respective upstream projects. Do not publish archives or
weights without checking redistribution rights.

## Maintainers: build, transfer, test

Only the **builder** needs Nix with flakes enabled. There is no Nix-in-Podman
bootstrap on consumer machines. Start with the four archives for JUMP-lite and
Cellpose, then the next catalogue entries:

```bash
nahual-container build dinov2 --output artifacts/dinov2.tar.gz
nahual-container build morphem --output artifacts/vit.tar.gz
nahual-container build subcell --output artifacts/subcell.tar.gz
nahual-container build cellpose --output artifacts/cellpose.tar.gz
nahual-container build unidino --output artifacts/unidino.tar.gz
nahual-container build charm --output artifacts/charm.tar.gz
```

`build` refuses overwrites, writes a `.sha256` sidecar, and prints JSON provenance.
All recipes are bundled in `src/nahual/oci/`, with a committed `flake.lock`.
They reuse upstream model **applications**, pinning both the model commit and
its `nahual-flake` input (0.0.11). No upstream checkout/lock is modified. This
fixes, in particular, SubCell's earlier single-setup responder. Source and
protocol labels come from the locked input revisions, not an overridden root
flake's possibly missing `self.rev`. Tests enforce agreement between the lock
and catalogue. All runtime closures travel in the archive, not as host
dependencies.

Build the client wheel with `uv build --wheel`. On a **disposable Ubuntu VM**
with SSH access, install `podman` and `python3-venv`, configure a rootless user,
and ensure `podman info` works. The following test copies the wheel and archives,
installs an ordinary pip client, rejects a guest with `/nix` or a `nix` command,
and runs CPU inference using rootless Podman over **both TCP and Unix sockets**.
It also repeats setup/inference on each live server:

```bash
python scripts/validate-oci-vm.py \
  --target nahual@127.0.0.1 --port 2222 --identity /path/to/vm-key \
  --wheel dist/nahual-0.0.11-py3-none-any.whl --artifacts artifacts \
  --results artifacts/vm-results.json

# Continue with the next recipes (license-safe uniDINO test):
python scripts/validate-oci-vm.py \
  --target nahual@127.0.0.1 --port 2222 --identity /path/to/vm-key \
  --wheel dist/nahual-0.0.11-py3-none-any.whl --artifacts artifacts \
  --models unidino charm --results artifacts/vm-next-results.json

# scDINO needs a separately supplied checkpoint already in the guest:
# --models scdino --guest-models-dir /path/in/guest/containing/scdino.pth
# --server-port 5556 selects another guest port for independent validation.
```

The validator removes only its uniquely named containers and volumes, preserves
images for debugging, and saves logs, revisions, checksums, shapes, and timing.
It does not prune the guest's storage or touch unrelated host containers/GPUs.
A `recipe` entry without a smoke specification requires its model-specific
integration test before claiming fresh validation. DINOv3 and EmbedSeg smoke
specifications explicitly use random initialization; InstanSeg uses its
`brightfield_nuclei` checkpoint. These checks validate deployment and transport,
not biological accuracy or equivalence to a reference benchmark.
See [validation](validation.md)
for this branch's actual results and remaining work.
