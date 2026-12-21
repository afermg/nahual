# OCI validation snapshot — 2026-11-01

**Historical direct-exec archives.** These results do not validate the newer
Nix-backed `nix1` images. See [the publication record](publication.json) and
[Nix-backed validation](validation-nix1.md) for that release's actual status.

## Verified in this snapshot

An isolated **Ubuntu 24.04 x86-64 KVM VM**, with **rootless Podman 4.9.3**
and a pip-installed Python 3.12 client, successfully deployed these archives.
The guest had **neither `/nix` nor a `nix` executable**. Only archive files and
the client wheel were transferred; the host's Nix store was not mounted.

Every row passed real setup/inference over **both TCP and Unix sockets**, then
repeated setup/inference on each still-running server. Array shapes, finite
values, integer segmentation dtype, and relevant checkpoint metadata were
checked. This is deployment smoke testing, not an accuracy benchmark.

| Model | Output | Checkpoint / scope |
|---|---|---|
| DINOv2 | `(1, 384)` float32 | Pretrained ViT-S/14 |
| MorphEM | `(1, 768)` float32 | Pretrained, two channels |
| OpenPhenom | `(1, 384)` float32 | Pretrained, five channels; same image as MorphEM |
| SubCell | `(1, 1536)` float32 | Pretrained `mae_contrast_supcon_model`, `rybg` |
| Cellpose | `(128, 128)` uint16 | Pretrained; synthetic Gaussian input |
| uniDINO | `(1, 768)` float32 | **Random initialization only**; no separately licensed weights fetched |
| WND-CHARM | `(1, 10)` float32 | Classical Pixel Intensity Statistics, two channels; not the entire feature suite |

Exact source/protocol revisions, archive SHA-256 digests, and test scope are in
[`validation.json`](validation.json). Raw per-call JSON reports include the
actual wheel digest, setup replies, both transports, repeated calls, timings,
and server logs. Generate your own with
[`scripts/validate-oci-vm.py`](../scripts/validate-oci-vm.py).

## Problems found and fixed during virtualization testing

- **Unverifiable source labels:** directly overriding an upstream root flake's
  protocol input could remove `self.rev`, yielding an image labelled `unknown`.
  The loader correctly rejected it. Recipes now wrap locked model applications
  and explicitly label their model/protocol revisions; verification was not
  weakened to accept `unknown`.
- **Startup race:** Podman's TCP forwarder could accept connections while a
  slow Python server was still importing or ensuring its checkpoint. An early
  MorphEM/SubCell attempt failed with NNG `Connection shutdown`. `smoke` now
  waits for an actual asynchronous NNG handshake without sending any model
  request. Both failed cases passed their subsequent complete TCP/IPC reruns.
- **Legacy SubCell setup handling:** the bundled protocol pin updates its
  earlier single-setup responder. Repeated setup/inference passed on both
  transports, not only a cold first call.

The hashes identify the tested artifacts. The final client wheel was also
rechecked against all seven already-imported images: both transports and
repeated calls passed again, and container inspection confirmed
`NVIDIA_VISIBLE_DEVICES=void` from the launcher. This second pass reused the
previously checksum-validated images rather than reimporting archives. The
recipe's matching default changes image metadata; actual GPU/CDI execution
remains unvalidated.

## Other checks

- **82 passed, 1 version-specific skip** on Python 3.12.
- **82 passed, 1 version-specific skip** on Python 3.13. The two skips cover
  opposite shared-memory compatibility branches; neither indicates a skipped
  OCI test.
- Ruff checks and formatting passed for the added Python code.
- `nix flake check path:./src/nahual/oci --no-build` evaluated **all 15 image
  recipe outputs**. Evaluation is not a successful image build or inference
  claim for the remaining models.
- The wheel contains the CLI, catalogue, complete OCI recipes, and their lock.

## Continuing down the list

The next batch targets DINOv3, ChannelSFormer, DeepProfiler, InstanSeg, EmbedSeg,
and MegaSeg, with bounded build attempts followed by the same clean-VM checks.
The first DINOv3 attempt reached its ten-minute cold-build budget without
producing an archive; that is not an inference failure.
This snapshot does **not** pre-claim those results. scDINO's initial cold build
was deferred rather than allowing an unbounded CUDA dependency rebuild; its
checkpoint-backed smoke specification requires an explicit guest model
mount. Its previously available checkpoint is not bundled into the image.
Trackastra and BABY have recipes but require their model-specific integration
checks (Trackastra uses a custom responder; BABY uses HTTP).

Older ChannelSFormer/DeepProfiler/MegaSeg logs failed at cache HTTP 522 errors;
that is not evidence that their dependencies are intrinsically incompatible.
Fresh bounded attempts distinguish cache/build availability from inference.
CellSAM, StarDist, micro-sam, Spotiflow, Ultrack, BioImageIO variants, and
CellWhisperer remain rollout work, rather than being presented as verified.

**Not validated:** GPU/CDI inference or passthrough, SELinux hosts,
macOS/Windows host clients, cross-container shared memory, Docker, registry
publication, model accuracy, or numerical equivalence to benchmark outputs.
