# Progress

## What Works

- DDCM repository cloned from GitHub (DDCM-2025/ddcm-compressed-image-generation)
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- Evaluation infrastructure complete (eval/metrics.py with FID, PSNR, LPIPS computation)
- All scripts written (download.sh, evaluate.sh, method.sh, reproduce.sh, baseline.sh, run.sh)
- reference.json populated with paper's numbers from all tables
- Kodak24 dataset confirmed available (24 images at 512×512)
- SD 2.1 base model downloaded at `/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/`
- PyTorch and torchvision wheels cached for fast installation

## Current Status

**Container build issue being addressed** - Changed container.def to use nvcr.io base image (NVIDIA CUDA 12.1) instead of Docker Hub ubuntu. This should avoid the rate limiting issue.

## Results

**Not run yet** - container build needs to succeed first before running actual experiments.

## Issues

Previous issue:
- Docker Hub rate limiting preventing container build

Current solution:
- Changed container.def to use `nvcr.io/nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04` base image
- This should have higher rate limits for ML/AI workloads
- Test job submitted to verify container builds successfully

## Next Steps

If container build succeeds:
1. Run actual DDCM compression on Kodak24 dataset
2. Evaluate results (FID, PSNR, LPIPS)
3. Compare with paper's reported numbers

## Deviations from Paper

**Acceptable deviations:**
- Using `Manojb/stable-diffusion-2-1-base` (public community copy) instead of gated `stabilityai/stable-diffusion-2-1-base`
- Changed container base to nvcr.io to work around Docker Hub rate limiting
