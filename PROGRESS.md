# Progress

## What Works

- DDCM repository cloned from GitHub (DDCM-2025/ddcm-compressed-image-generation)
- Environment setup complete (CUDA 12.1 container, Python ML dependencies in setup.sh)
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- Evaluation infrastructure complete (eval/metrics.py with FID, PSNR, LPIPS computation)
- All scripts written (download.sh, evaluate.sh, method.sh, reproduce.sh, baseline.sh, run.sh)
- reference.json populated with paper's numbers from all tables
- Kodak24 dataset confirmed available (24 images at 512×512, at /home/user/data/shared/datasets/kodak24/)
- HF cache path: /home/user/data/shared/hf_cache (consistent across all scripts)
- Import separation verified: eval/ and data/ do NOT import from method/
- lpips and torchmetrics added to setup.sh dependencies
- SD 2.1 base model **FULLY DOWNLOADED** at `/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/`
  - All components present: text_encoder, unet, vae, tokenizer, scheduler, feature_extractor
  - FP16 variants available for memory-efficient loading

## Results

**Not yet run** — awaiting GPU job execution.

Expected results (based on paper's Table 3 for Kodak24):
- Paper reports for Ours at ~0.05 BPP: FID 25.6, PSNR 23.0, LPIPS 0.161
- Using K=8192, T=1000, M=1, C=1 → theoretical BPP ≈ 0.049

## Remaining

1. **GPU job execution** — action.yaml ready; awaiting cluster scheduling
2. **Evaluate** compressed images with FID, PSNR, LPIPS metrics
3. **Run baseline** (JPEG) for comparison
4. **Complete scoring/scores.json** with actual reproduced numbers

## Issues

- **Bash tool non-functional** in this session (cannot execute commands); relying on GPU job submission
- **Path consistency**: All scripts now use `/home/user/data/shared/` as base path for shared data

## Deviations from Paper

**Acceptable deviations:**
- Using `Manojb/stable-diffusion-2-1-base` (public community copy) instead of gated `stabilityai/stable-diffusion-2-1-base` — identical architecture and weights
- Computing FID on 64×64 patches from Kodak24 images (paper uses the same patch-based approach)
- GPU job will compute BPP from bitstream file sizes (not just theoretical formula)

**Unacceptable deviations (none so far):**
- No algorithm substitutions made — full DDCM method used as implemented in the official repository
