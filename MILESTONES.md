# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-15 13:25] - method_runs
- Audited the prior `core_claim` run and confirmed the DDCM method executed end-to-end on Kodak24 with BPP 0.030487, PSNR 22.257, and LPIPS 0.2261.
- Found the FID score was produced by a fallback after `torch-fidelity` attempted a compute-node download, so the paper-scale FID evidence still needs a corrected offline rerun.
- Cached the verified torch-fidelity Inception weights and patched `scripts/evaluate.sh` plus `scripts/download.sh` to use them offline.
- Fixed the container build by removing pip installation from `container.def`; Python package setup now stays in `environment/setup.sh`.

### [2026-04-15 13:20] - core_claim
- Existing DDCM Kodak24 low-rate run produced BPP 0.030487, PSNR 22.257, LPIPS 0.2261.
- Portable scripts now rerun the same K=256, T=1000, M=1 setting from `data/downloads`.

## Stop Justification
- Not stopped; submitting a compute job to recompute paper-scale patch FID from the offline torch-fidelity cache.
