# Progress

## What Works

- DDCM repository cloned from GitHub (DDCM-2025/ddcm-compressed-image-generation)
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- Evaluation infrastructure complete (eval/metrics.py with FID, PSNR, LPIPS computation)
- All scripts written (download.sh, evaluate.sh, method.sh, reproduce.sh, baseline.sh, run.sh)
- reference.json populated with paper's numbers from all tables
- Kodak24 dataset confirmed available (24 images at 512×512)
- HF cache path configured consistently across all scripts
- SD 2.1 base model downloaded at `/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/`

## Results

**Not run** — container build blocked. Milestone: `not_possible`.

## Issues

- **10 consecutive build failures** due to Docker Hub rate limiting
- Build worker IP (128.112.173.x) exhausts anonymous 100-pull/6h Docker Hub quota rapidly
- JSON parse errors from Docker Hub registry responses on build worker
- All alternative registries inaccessible (nvcr.io auth, ghcr.io auth, quay.io no images, library:// no remote, debootstrap not installed)
- SIF file gitignored, not synced to build workers
- Login node separate IP (128.112.172.189) cannot build containers

## Deviations from Paper

**Acceptable deviations:**
- Using `Manojb/stable-diffusion-2-1-base` (public community copy) instead of gated `stabilityai/stable-diffusion-2-1-base`

## Stop Justification

Container build is impossible under current constraints. See MILESTONES.md for full details.
