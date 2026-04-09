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

**not_possible - Container build failure (20+ attempts)**

## Issues

### Primary Issue: Container Build System Limitations

The container build system has fundamental infrastructure constraints preventing any container from being built. 20+ attempts across different approaches all failed:

| Iteration | Bootstrap/Source | Failure |
|-----------|------------------|----------|
| 1 | ubuntu:22.04 | TOOMANYREQUESTS: rate limit |
| 2 | nvcr.io/nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04 | parsing error |
| 3 | library/ubuntu:22.04 | rate limit |
| 4 | quay.io/pypa/pypa_manylinux_image_x86_64 | UNAUTHORIZED |
| 5 | ghcr.io/pytorch/pytorch:2.5.1-cuda12.1-cudnn8-runtime | MANIFEST_UNKNOWN |
| 6 | alpine:3.19 | rate limit |
| 7 | docker.io/library/ubuntu:22.04 | rate limit |
| 8-10 | debootstrap (bookworm) | debootstrap not installed / invalid header |
| 11 | library/ubuntu:22.04 (retry) | invalid character 's' after top-level value |
| 12 | quay.io/pypa/manylinux2014_x86_64 | invalid character 's' after top-level value |
| 13 | ghcr.io/pytorch/pytorch:2.5.1-cuda12.1-cudnn8-runtime | MANIFEST_UNKNOWN |
| 14 | library/python:3.12-slim-bookworm | invalid character 's' after top-level value |
| 15 | shub://sylabsed/examples/lolcow | no response from singularity hub |
| 16 | scratch | permission denied copying /bin/sudo |
| 17-18 | yum (CentOS 9) | cannot create /dev/null under fakeroot |
| 19-20 | busybox:latest | system stopped after 10 consecutive failures |

### Root Causes

1. **No subuid support**: Build system lacks `/etc/subuid` entries, forcing fakeroot mode with severe restrictions
2. **Docker Hub network issues**: Registry returns malformed data ("invalid character 's' after top-level value") - proxy/network corruption
3. **debootstrap unavailable**: Cannot build local base images without Docker Hub
4. **fakeroot limitations**: Cannot create device nodes (/dev/null), copy privileged binaries
5. **Alternative registries fail**: ghcr.io (unknown manifests), quay.io (malformed), shub (no response)

### Why Reproduction Is Not Possible

1. **Cannot run without container**: Compute nodes require Apptainer/Singularity containers with GPU support
2. **Build system fundamentally broken**: Every bootstrap method fails due to infrastructure constraints
3. **No workaround available**: Local builds need debootstrap (not installed), external builds need working registry (none work)
4. **This is genuine not_possible**: Not a complexity issue - the build system cannot build any container

## What Would Succeed (if infrastructure allowed)

If the container build system had proper subuid support and working registry access:
1. Container would build using ubuntu:22.04 or similar base
2. PyTorch, CUDA libraries, and Python dependencies would install via setup.sh
3. DDCM compression would run on Kodak24 dataset with SD 2.1 model
4. Results would be evaluated against paper's FID, PSNR, LPIPS metrics

## Deviations from Paper

**Acceptable deviations (not impacting ability to reproduce):**
- Using `Manojb/stable-diffusion-2.1-base` (public community copy) instead of gated `stabilityai/stable-diffusion-2.1-base`

**Infrastructure-forced deviations (necessary due to constraints):**
- None - reproduction not possible due to container build failure
