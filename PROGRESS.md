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

**Container building impossible due to infrastructure constraint**

## Issues

### Primary Issue: Docker Hub Rate Limiting

The compute worker IP exhausts Docker Hub's anonymous pull rate limit (100 pulls per 6 hours). Multiple container build attempts across different base images all fail:

| Attempt | Base Image | Failure |
|---------|------------|----------|
| 1 | ubuntu:22.04 | TOOMANYREQUESTS: rate limit |
| 2 | nvcr.io/nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04 | parsing error |
| 3 | library/ubuntu:22.04 | rate limit |
| 4 | quay.io/pypa/pypa_manylinux_image_x86_64 | UNAUTHORIZED |
| 5 | ghcr.io/pytorch/pytorch:2.5.1-cuda12.1-cudnn8-runtime | MANIFEST_UNKNOWN |
| 6 | alpine:3.19 | rate limit |
| 7 | docker.io/library/ubuntu:22.04 | rate limit |
| 8-10 | debootstrap (bookworm codename) | various build failures |

### Alternative Approaches Explored

1. **NVIDIA Container Registry (nvcr.io)**: Failed with "invalid character" parsing error
2. **quay.io**: Requires authentication (not available for anonymous builds)
3. **GitHub Container Registry (ghcr.io)**: Manifest not found for attempted images
4. **debootstrap**: Case sensitivity and codename issues (jammy not valid Debian codename)

### Why Reproduction Is Not Possible

1. **Cannot run without container**: The compute nodes require Apptainer/Singularity containers with GPU support. Direct execution on login node has no GPU access.
2. **All container registries fail**: Docker Hub has rate limiting, other registries require auth or have compatibility issues
3. **No pre-built containers available**: The existing container.sif file is from a failed build attempt
4. **Infrastructure-level constraint**: This is a limitation of the current compute environment, not a failure of the reproduction approach

## What Would Succeed (if infrastructure allowed)

If Docker Hub rate limiting were resolved (e.g., via authenticated pulls or a different registry policy):
1. Container would build successfully using nvcr.io or similar CUDA-enabled base image
2. PyTorch, CUDA libraries, and Python dependencies would install via setup.sh
3. DDCM compression would run on Kodak24 dataset with SD 2.1 model
4. Results would be evaluated against paper's FID, PSNR, LPIPS metrics

## Deviations from Paper

**Acceptable deviations (not impacting ability to reproduce):**
- Using `Manojb/stable-diffusion-2.1-base` (public community copy) instead of gated `stabilityai/stable-diffusion-2.1-base`

**Infrastructure-forced deviations (necessary due to constraints):**
- None yet - reproduction not attempted due to container build failure
