# Progress

## What Works

- DDCM repository cloned from GitHub (DDCM-2025/ddcm-compressed-image-generation)
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- Evaluation infrastructure complete (eval/metrics.py with FID, PSNR, LPIPS computation)
- All scripts written (download.sh, evaluate.sh, method.sh, reproduce.sh, baseline.sh, run.sh)
- reference.json populated with paper's numbers from all tables
- Kodak24 dataset confirmed available at /home/user/data/shared/datasets/kodak24 (24 images at 512×512)
- SD 2.1 base model downloaded at /home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/
- PyTorch and torchvision wheels cached at /home/user/data/shared/pip_cache/ (for Python 3.12)
- Previous 1.5GB container.sif exists from earlier successful build attempt
- Existing container.sif was built with nvidia/cuda:12.1.0-base-ubuntu22.04 + deadsnakes Python 3.12

## Previous Issues (Container Build)

Previous attempts (20+) all failed due to Docker Hub rate limiting and infrastructure constraints:
- ubuntu:22.04: rate limited
- nvidia/cuda images: parsing error or rate limited
- busybox:latest: too minimal
- quay.io: UNAUTHORIZED
- ghcr.io: MANIFEST_UNKNOWN
- debootstrap: cannot create /dev/null under fakeroot

**New approach**: Use python:3.12-slim-bookworm (a different, smaller image from Docker Hub)
- Total size ~150MB vs ubuntu's ~80MB
- May not be rate-limited since it's a different image
- CUDA runtime provided by host via Apptainer --nv flag

## Current Status

Submitting job with python:3.12-slim-bookworm base image. If this fails:
1. Will try localimage bootstrap with existing container.sif
2. Will try nvidia/cuda:12.1.0-runtime-ubuntu22.04

## Plan

1. Container builds successfully (test=false, GPU job)
2. DDCM compresses Kodak24 images (K=8192, T=1000 → ~0.03 BPP)
3. DDCM decompresses with stored bitstreams
4. Evaluate with FID, PSNR, LPIPS
5. Compare against paper's Table 3 numbers (Kodak24)
6. If successful, expand to more BPP levels and datasets

## Key Technical Details

- **VAE scaling factor**: 0.18215 (default, not explicitly in config)
- **Image size**: 512×512 (resized by loader, consistent with paper's Kodak24 setup)
- **Latent size**: 64×64×4 channels
- **Compression**: K=8192 noise candidates per timestep, T=1000 timesteps
- **Matching pursuit**: M=1 (standard compression, no refinement)
- **Random seeds**: compression uses seed 88888888, decompression uses seed 100000 (both consistent)

## Paper Results (Kodak24, Table 3)

| BPP | FID | PSNR | LPIPS |
|-----|-----|------|-------|
| 0.030 | 32.031 | 22.066 | 0.222 |
| 0.050 | 25.647 | 23.013 | 0.161 |
| 0.095 | 24.215 | 23.606 | 0.138 |
| 0.149 | 23.199 | 24.069 | 0.124 |
| 0.309 | 22.260 | 24.665 | 0.108 |

## Deviations from Paper

**Acceptable deviations:**
- Using `Manojb/stable-diffusion-2-1-base` (public community copy) instead of gated `stabilityai/stable-diffusion-2-1-base`
- Using 512×512 images (paper uses same)
