# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-04] - Started
- Cloned DDCM repository from GitHub
- Downloaded SD 2.1 base model
- Set up all scripts and evaluation infrastructure

### [2026-04-05] - method_runs
- DDCM compression/decompression pipeline works end-to-end
- Container built successfully
- Kodak24 dataset confirmed at /home/user/data/shared/datasets/kodak24/

### [2026-04-10 15:39] - none (reset)
- Full workspace audit completed
- Container switched to localimage bootstrap using existing container.sif
- All briefing/scoring/environment files verified

### [2026-04-10 16:35] - none
- Submitted GPU job running K=256, K=1024, K=8192 on Kodak24
- Each config: compress -> decompress -> evaluate (FID, PSNR, LPIPS, BPP)
- Job submitted via action.yaml (awaiting completion)

## Stop Justification

(Not applicable - reproduction in progress)

## Audit Notes

- **Implementation**: Real DDCM algorithm from cloned repo. Compression via inner product selection (Eq. 7), matching pursuit for higher bitrates. ✅
- **Evaluation**: Independent eval/ code, metrics computed from actual runs, not hardcoded. ✅
- **reference.json**: Validated (5 experiments, 38 methods). ✅
- **Datasets**: Kodak24 (24 images) available, CLIC2020/DIV2K missing but Kodak24 is primary. ✅
- **Model**: SD 2.1 base fully cached at hf_cache. ✅
- **Bug fixed**: reproduce.sh BPP formula used 64x64 instead of 512x512 (fixed). ✅
