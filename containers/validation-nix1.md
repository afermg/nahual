# Nix-backed OCI validation — 2026-11-02

## Published publicly — verified 2026-11-04

Five images are public at `ghcr.io/afermg/nahual-*`: `nahual-dinov2`,
`nahual-vit`, `nahual-subcell`, `nahual-cellpose`, and `nahual-baby`. Each has a
full model/protocol revision tag ending in `-nix1` and a convenience `:nix1`
alias. Package settings and GitHub API metadata independently confirmed public
visibility. Credential-free registry requests returned HTTP 200 for anonymous
tokens, both tags' manifests, digest-addressed manifests, and config blobs.
Manifest hashes matched the recorded release digests. These checks used no
account cookies, PATs, netrc, proxies, or credential-helper fallback.

The earlier authenticated Podman pulls and inference tests remain the execution
evidence; the public-access check did not download all layers or rerun inference.
Package links, immutable registry digests, archive checksums, and detailed
inference results are recorded in [publication.json](publication.json).

## Actual scope

These are newly built **Nix-backed** images, not a retagging of the historical
direct-exec archives. Tests ran on x86-64 Linux (NixOS) with **rootless Podman
5.8.8**, CPU inference, no host Nix-store mount, and no GPU passthrough. Each
image contains Nix **2.31.2+1**, its own registered store, and an input-free
runtime flake. The entrypoint selects applications using `nix run --offline`.
The embedded Nix executable was also exercised with networking disabled.

Each image passed inference **before upload and again after a GHCR pull**.
The post-pull image IDs matched those tested before upload. NNG checks used
both TCP and a private Unix-socket mount, with repeated setup/inference on the
same live server for each transport. BABY used its real HTTP protocol, loaded
a pretrained model, and segmented twice on one session.

| Model | Image suffix | Observed CPU output / scope |
|---|---|---|
| DINOv2 | `dinov2` | `(1, 384)` float32, pretrained ViT-S/14 |
| MorphEM | `vit` | `(1, 768)` float32, two channels |
| OpenPhenom | `vit` | `(1, 384)` float32, five channels |
| SubCell | `subcell` | `(1, 1536)` float32, pretrained `mae_contrast_supcon_model`, `rybg` |
| Cellpose | `cellpose` | `(128, 128)` uint16 instance labels |
| BABY | `baby` | `v0.30.7`; one `64×64×1` tile, three cells on both repeated calls, valid mask/edge coordinates |

BABY used `yeast-alcatras-brightfield-sCMOS-60x-1z`. Its locked upstream package
was built with the **official TensorFlow 2.13.0 wheel through Nix**, preserving
the upstream TensorFlow version while avoiding a source TensorFlow/NCCL/MPI
rebuild. ImageIO's optional codec build-time tests were disabled to avoid a
CUDA OpenCV build; its runtime code was not changed. Import checks and the
real BABY HTTP segmentation tests passed. These packaging choices are in
[`baby.nix`](../src/nahual/oci/baby.nix), including the wheel's fixed hash.

Checkpoints downloaded during validation remained in test volumes, not image
layers. No container was committed after testing. An image digest does not pin
external model downloads or DINOv2's Torch Hub source. These are deployment
smoke tests, **not accuracy tests or numerical-equivalence claims**.

## Other checks and evidence

- Python 3.12: **98 passed, 1 version-specific shared-memory skip**.
- Ruff checks/formatting and Nix formatting passed.
- The rebuilt client wheel includes the CLI, catalogue, all OCI recipes, the
  TensorFlow wheel recipe, and the committed lock.
- `nix flake check --no-build` passed for **all 15 image outputs**. Evaluation
  does not establish successful builds/inference for models outside this release.
- Test containers and cache volumes were uniquely named and removed. Other
  containers, volumes, host stores, and GPU workloads were not pruned.

Raw before/after-pull reports and logs are retained locally in
`/work/users/amunoz/projects/nahual_oci_run/ghcr-nix1/`. Public-visibility receipts
and anonymous registry verification are retained in
`/work/users/amunoz/projects/nahual_oci_run/ghcr-nix1-public/`. Built archives and
checksum sidecars are retained under
`/work/users/amunoz/projects/nahual_oci_run/artifacts/ghcr-nix1/`, with Nix GC roots
protecting the archive paths.

Re-run with:

```bash
python scripts/validate-oci-local.py --results artifacts/local-results.json
```

**Not validated for this release:** GPU/CDI inference, Docker execution,
SELinux, macOS/Windows host clients, cross-container shared memory, biological
accuracy, or equivalence to benchmark outputs. The older validation snapshot
must not be substituted for fresh checks of these images.
