# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-10] - none
- Debugged container build failures (20+ previous attempts)
- Key finding: pre-built container.sif exists (1.5GB) from nvidia/cuda:12.1-runtime-ubuntu22.04 + Python3.10 + pip
- Using localimage bootstrap with existing container.sif - no external image pulls needed
- setup.sh installs PyTorch and all ML packages on compute nodes
- DDCM code (ddcm-repo) already cloned and studied
- Kodak24 dataset at /home/user/data/shared/datasets/kodak24/ (24 images)
- SD 2.1 base model cached at /home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/
- Submitted job for DDCM compression on Kodak24 (K=8192, T=1000, M=1)

## Previous Attempts (Container Build)

| Approach | Result |
|----------|--------|
| python:3.12-slim-bookworm | Registry malformed response |
| nvidia/cuda:12.1.0-runtime-ubuntu22.04 | TOOMANYREQUESTS (Docker Hub) |
| localimage (container.sif) - prior attempt | UID/GID remap failure under fakeroot (in %post) |
| debootstrap | Not installed on build system |
| shub://singularityhub/ubuntu | No response |
| ghcr.io/nvidia/cuda | DENIED |
| tar bootstrap (./data/rootfs.tar) | Build system tries to pull ghcr.io instead |
| **localimage (pre-built container.sif)** | **Current approach - submitted** |

## Key Technical Details

- **VAE scaling factor**: 0.18215 (default, from diffusers for SD 2.1)
- **Image size**: 512×512 (from VAE: 64 * 0.18215 * 8 ≈ 512)
- **Latent size**: 64×64×4 channels
- **Compression**: K=8192 noise candidates per timestep, T=1000 timesteps
- **Matching pursuit**: M=1 (standard compression, no refinement)
- **BPP formula**: (T-1) * log2(K) / image_size^2 ≈ 0.0495 for K=8192, T=1000
- **Note**: The paper reports 0.030 BPP for the same settings - possible discrepancy in image size or VAE configuration used in the paper

## Paper Results (Kodak24, Table 3)

| BPP | FID | PSNR | LPIPS |
|-----|-----|------|-------|
| 0.030 | 32.031 | 22.066 | 0.222 |
| 0.050 | 25.647 | 23.013 | 0.161 |
| 0.095 | 24.215 | 23.606 | 0.138 |
| 0.149 | 23.199 | 24.069 | 0.124 |
| 0.309 | 22.260 | 24.665 | 0.108 |

## Note on BPP Discrepancy

The DDCM code uses `(T-1) * log2(K) / imsize^2` for BPP calculation. With SD 2.1's image_size=512:
- K=8192, T=1000: BPP ≈ 0.0495
- The paper reports 0.030 for the same K=8192, T=1000

This suggests the paper may use a different image resolution (e.g., 768×768 instead of 512×512) or different VAE configuration. The discrepancy will be documented when results are obtained.
