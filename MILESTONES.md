# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-10] - method_runs
- DDCM repository cloned and studied (DDCM-2025/ddcm-compressed-image-generation)
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- Evaluation infrastructure complete (eval/metrics.py with FID, PSNR, LPIPS computation)
- All scripts written (download.sh, evaluate.sh, method.sh, reproduce.sh, baseline.sh, run.sh)
- reference.json populated with paper's numbers from all tables
- Kodak24 dataset downloaded (24 images at 512×512, ~700KB each)
- SD 2.1 base model cached at /home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/
- container.sif (1.5GB) pre-built from nvidia/cuda:12.1-runtime-ubuntu22.04 + Python
- setup.sh installs PyTorch, diffusers, transformers, lpips, torch-fidelity, etc.
- container.def uses localimage bootstrap with pre-built container.sif
- run.sh updated with DDCM compression/decompression pipeline and evaluation
- Submitting job: DDCM compress Kodak24 (K=8192, T=1000, M=1) → decompress → evaluate FID/PSNR/LPIPS

### [2026-04-10] - none
- Previous iteration: container build debugging (20+ attempts)
- Previous iteration: identified BPP discrepancy (paper reports 0.030, code gives ~0.049 for K=8192)
- Previous iteration: Kodak24 dataset was corrupted (0-byte files) — re-downloaded successfully
