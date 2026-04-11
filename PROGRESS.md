### [2026-04-11] - method_runs (submitting)
- Fixed model loading: Added HF_HUB_OFFLINE=1 to prevent HF network calls
- Set fallback model path to local cache (/home/user/data/shared/hf_cache)
- Converted DDCM repo from git submodule to regular tracked files (ddcm_work/)
- Updated run.sh to use T=1000 (BPP~0.030, matches paper's K=256 config)
- Submitted job: compress + decompress + evaluate on Kodak24
- Expected: BPP~0.030, FID~32, PSNR~22 (paper values for K=256, T=1000)


- DDCM repository cloned from GitHub (DDCM-2025/ddcm-compressed-image-generation)
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- Evaluation infrastructure complete (eval/metrics.py with FID, PSNR, LPIPS computation)
- All scripts written (download.sh, evaluate.sh, method.sh, reproduce.sh, baseline.sh, run.sh)
- reference.json populated with paper's numbers from all tables
- Kodak24 dataset confirmed available at /home/user/data/shared/datasets/kodak24 (24 images at 512×512)
- SD 2.1 base model downloaded at /home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/
- Container (container.sif, ~6GB) built and verified

## Method Implementation (DDCM Algorithm)

The DDCM algorithm is implemented in the cloned repo at `/home/user/method/ddcm-repo/`:

1. **Compression (`latent_runners.py::compress`)**:
   - Encode image to latent: `VAE.encode(x).latent_dist.mode() * scaling_factor`
   - For each timestep, generate K Gaussian noise candidates
   - Select noise that maximizes dot product with residual: `argmax_k <C_i(k), x_0 - x_hat_0|i>` (Eq. 7)
   - For M>1, use matching pursuit to refine noise selection
   - Store indices as compressed bitstream

2. **Decompression**:
   - Load stored indices from binary file
   - Reconstruct noise from codebook entries
   - Run DDCM reverse process with reconstructed noise

3. **BPP calculation**: `(T-1) * ceil(log2(K)) / (H*W)` for M=1

## Key Technical Details

- **VAE scaling factor**: 0.18215 (SD 2.1 default)
- **Image size**: 512×512
- **Latent size**: 64×64×4 channels
- **Random seeds**: compression seed 88888888, decompression seed 100000
- **Compression scheme**: M=1 (standard, no matching pursuit refinement)

## Paper Results (Kodak24, Table 3)

| BPP | FID | PSNR | LPIPS |
|-----|-----|------|-------|
| 0.030 | 32.031 | 22.066 | 0.222 |
| 0.050 | 25.647 | 23.013 | 0.161 |
| 0.095 | 24.215 | 23.606 | 0.138 |
| 0.149 | 23.199 | 24.069 | 0.124 |
| 0.309 | 22.260 | 24.665 | 0.108 |

## Configurations Tested

- K=256 (T=1000, M=1) → BPP ≈ 0.030
- K=1024 (T=1000, M=1) → BPP ≈ 0.038
- K=8192 (T=1000, M=1) → BPP ≈ 0.050

## Deviations from Paper

**Acceptable deviations:**
- Using `Manojb/stable-diffusion-2-1-base` (public community copy) instead of gated `stabilityai/stable-diffusion-2-1-base`
- Using 512×512 images (paper uses same)
- Matching pursuit (M>1) not tested in first run

## Plan

1. Run compression with K=256, 1024, 8192 on Kodak24
2. Evaluate results (FID, PSNR, LPIPS, BPP)
3. Compare against paper's Table 3
4. If core claim validated, expand to more BPP levels
5. If time permits, test on CLIC2020 or other datasets
