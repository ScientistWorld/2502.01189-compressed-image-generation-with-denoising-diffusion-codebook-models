### [2026-05-15 16:28] - CPU validation job completed
- Job `aff11a55-fba` completed successfully with exit code 0 on a CPU test node.
- The job evaluated all 24 Kodak24 decompressions from the DDCM K=256/T=1000 run and refreshed the active score: BPP=0.030487, PSNR=22.257, SSIM=0.8960, LPIPS=0.2261, FID=41.860.
- Train split refreshed to BPP=0.030487, PSNR=22.163, SSIM=0.8811, LPIPS=0.2252, FID=65.189.
- Test split refreshed to BPP=0.030487, PSNR=22.350, SSIM=0.9109, LPIPS=0.2271, FID=62.664.
- The container run validated both split score files, and local `python3 validate.py --compare` passes after the job.
- Stderr contained only torchvision/LPIPS warnings. No method or evaluation failures remain for the active gym.

### [2026-05-15 16:16] - active audit before validation submit
- Paper extraction reconfirmed the central method as DDCM: replace reverse-process Gaussian noise with fixed finite codebooks, select compression indices by residual correlation, and decode by replaying the transmitted index sequence.
- The current method path `method/ddcm_work/ddcm/latent_runners.py::compress` implements the actual DDCM computation rather than a surrogate.
- Local checks passed: `python3 validate.py --compare`, shell syntax for all scripts, Python compilation for method/eval/baseline modules, and presence of all 24 Kodak originals plus all 24 decompressed outputs for the active K=256/T=1000 setting.
- `data/downloads/sd21-base` is not currently present on the login node, so full fresh reproduction still requires `scripts/download.sh`; the submitted job only refreshes evaluation from existing decompressions.
- Keeping the milestone at `core_claim_plus` and submitting a CPU validation job to refresh full/train/test scoring files inside the managed container.

### [2026-05-15 16:30] - reactivation audit and validation prep
- Re-audited the existing DDCM compression workspace after reactivation.
- Confirmed the active implementation in `method/ddcm_work/` preserves the paper's DDCM compression computation: SD 2.1 latent encoding, fixed seeded Gaussian codebooks, Eq. 7 residual dot-product index selection, matching-pursuit support, binary index bitstreams, and deterministic decompression replay.
- Restored the Kodak24 originals under `data/downloads/kodak24` from the verified r0k.us source so compute-node evaluation can run offline.
- Fixed environment packaging drift: Python dependencies are again installed by `environment/setup.sh` with `uv pip install --system`, while `environment/container.def` only installs OS packages.
- Updated `scripts/run.sh` so the next CPU validation job refreshes the main `scoring/scores.json` and the train/test split score files against the existing DDCM reconstructions.
- Current reproduced active score remains `Ours_0.030bpp`: BPP=0.030487, PSNR=22.197, LPIPS=0.2219, FID=41.537. Exploratory K=1024 result remains BPP=0.038109, PSNR=22.653, LPIPS=0.1949, FID=39.948.

### [2026-04-16 13:40] - final verification
- Kept the milestone at `core_claim_plus` after a final gym-quality audit.
- Found and fixed a real portability bug in `scripts/download.sh`: the previous Kodak24 GitHub mirror returned 404 for six images. All 24 Kodak URLs now use the verified r0k.us source, and the model/metric-weight URLs were rechecked.
- Removed generated scheduler logs from git tracking and cleaned ignored local rootfs/container/cache artifacts where possible.
- Neutralized reference experiment descriptions and added an explicit metric-coefficient rationale in `scoring/TARGETS.md`.
- `python3 validate.py --compare` and shell syntax checks pass. Active scoring remains Kodak24 low-rate compression, with broader paper settings left as documented expansion targets.

### [2026-04-16 13:24] - validation resubmission prep
- Re-audited the existing DDCM compression reproduction with two subagents and a local structural validation pass.
- Confirmed the implemented method still matches the paper's DDCM compression algorithm: fixed per-timestep Gaussian codebooks, residual dot-product index selection, bitstream replay, and SD 2.1 latent-domain encoding/decoding for Kodak24.
- Local `python3 validate.py --compare` passes for `reference.json`, active `scores.json`, train/test score files, import separation, split independence, and shared-path portability.
- Removed generated `data/compressed/` Kodak outputs from git tracking with `git rm --cached`; the working copies remain on disk for the validation job, while future clones rely on `scripts/reproduce.sh` or `scripts/method.sh` to regenerate outputs.
- Submitting a CPU test job to rerun `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and split score validation inside the managed container.

### [2026-04-16 07:46] - final verification complete
- Kept milestone at `core_claim_plus`.
- Rechecked method-agnostic briefing files, active scoring documentation, train/test score files, import separation, and shared-path portability.
- `python3 validate.py --compare` passes after the evaluator refactor; no additional heavy experiments were rerun during final verification.
- Final limitation remains breadth: `scores.json` actively scores the Kodak24 low-rate setting, while the higher-bitrate Kodak24 sweep is recorded as exploratory evidence and broader paper tables remain future expansion targets.

### [2026-04-16 07:43] - evaluator refactor pending verification
- Audited the existing DDCM reproduction with a subagent. The implementation still matches the paper's core latent DDCM compression computation: per-step Gaussian codebooks, residual dot-product selection, deterministic bitstream replay, and SD 2.1 VAE latent compression.
- Moved the active image-compression evaluator out of the shell heredoc and into `eval/compression_eval.py`, keeping `scripts/evaluate.sh` as a thin method-agnostic wrapper. This fixes the stale evaluator's decompressed-name matching and BPP calculation path.
- Local execution cannot verify metrics because the login-node Python lacks container dependencies such as NumPy; syntax compilation passed. Submitting a CPU test job to run `scripts/evaluate.sh`, train/test slice evaluation, and `validate.py --compare` inside the managed environment.

### [2026-04-16 05:39] - final verification
- Verified the workspace at claimed milestone `core_claim_plus`.
- Fixed method leakage in from-scratch-facing documentation: `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` now describe only the task, output contract, and metrics.
- Rewrote `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and `scoring/TARGETS.md` to keep guidance high-level and method-safe.
- Corrected the LPIPS coefficient in `scoring/reference.json` from a constraint sign to a positive benefit weight with `higher_is_better: false`.
- Verified all download URLs used by `scripts/download.sh` resolve with HTTP 200, no committed code references `shared/`, train/test splits are disjoint, and `python3 validate.py --compare` passes.

### [2026-04-16 05:24] - packaging audit
- Validated the current scored contract with `python3 validate.py --compare`; `reference.json`, `scores.json`, train/test score files, import separation, and offline path checks all pass.
- Moved the JPEG sanity baseline implementation into `baseline/jpeg.py` so method, evaluation, and baseline code remain separated.
- Tightened `scoring/TARGETS.md` to describe only targets represented by the current scored contract, while leaving unrun paper experiments as documented expansion targets.
- Fixed `action.yaml` to include the required exact milestone field: `core_claim_plus`.

### [2026-04-16 05:05] - core_claim_plus
- Job `1c24317a-07f` finished the resumed K=1024 Kodak24 run. The earlier timeout left 21 compressed bitstreams; the resumable runner completed the remaining files, decompressed all 24 images, and evaluated them.
- K=1024 result: BPP=0.038109, PSNR=22.653, LPIPS=0.1949, FID=39.948.
- Compared with the verified K=256 result (BPP=0.030487, PSNR=22.197, LPIPS=0.2219, FID=41.537), the higher-codebook setting improves all quality metrics at a higher bitrate, supporting the paper's rate-quality behavior beyond the minimum core setting.
- `validate.py --compare` initially failed because the validator only accepts method keys present in `reference.json`. Fixed `scripts/evaluate.sh` so non-reference exploratory sweeps are stored in `scoring/exploratory_scores.json`, while `scoring/scores.json` remains the paper-comparison contract.
- Final local validation passes.

### [2026-04-16 04:42] - K=1024 resume fix
- Job `180b9ba5-755` was killed with exit code -9 after the one-hour scheduler limit, not because of a method error. It completed the existing K=256 evaluation and partially compressed the K=1024 Kodak24 setting.
- Partial outputs are useful: 21 of 24 K=1024 images have `*_noise_indices.bin` files, but no K=1024 decompressed images or scores were produced before timeout.
- Added resume guards to `method/ddcm_work/latent_compression.py`: compression now skips images with both compressed preview and bitstream present, and decompression skips images whose `*_decomp.png` already exists.
- Updated `scripts/run.sh` to resume the K=1024 run directly instead of spending time re-evaluating the already validated K=256 result.

### [2026-04-16 03:36] - audit and expansion prep
- Audited the existing DDCM implementation and evaluation separation after the milestone reset. The method code implements the paper's latent DDCM compression loop, including per-step Gaussian codebooks, dot-product residual selection, matching-pursuit support for M>1, and deterministic decompression replay.
- Re-ran `python3 validate.py --compare`; the current K=256 Kodak24 result remains structurally valid and numerically plausible against the paper's Table 3.
- Found and fixed an evaluation integrity issue: `scripts/evaluate.sh` previously hardcoded K=256, T=1000, M=1, C=1 and always wrote `Ours_0.030bpp`, even if the method was run with different compression parameters.
- Parameterized evaluation with the actual K/T/M/C values, updated `scripts/method.sh` and `scripts/run_eval_only.sh` to pass them through, and prepared a K=1024 Kodak24 job to test DDCM beyond the minimum low-rate setting.

### [2026-04-16 03:55] - core_claim restored
- Job `b414233e-984` completed the corrected offline Kodak24 evaluation on compute nodes and `validate.py --compare` passed.
- Current reproduced metrics for `Ours_0.030bpp`: BPP=0.030487, PSNR=22.197, LPIPS=0.2219, FID=41.537.
- The distortion metrics match the paper's low-rate Kodak24 result (PSNR=22.066, LPIPS=0.222). FID is worse than the paper's 32.031, so higher-rate or multi-K reproduction remains useful future work, but the method demonstrates DDCM compression at the target bitrate.
- Clarified the implementation of the initial x_T draw as the paper's K=1 initial codebook entry.

### [2026-04-15 13:35] - container build fix
- Scheduler rejected the job before submission because `environment/container.def` installed `uv` with pip inside `%post`.
- Fixed `container.def` so `%post` only installs OS/apt packages.
- Moved the optional `uv` bootstrap into `environment/setup.sh`, which is the allowed Python dependency installation phase.

### [2026-04-15 13:25] - audit found FID cache issue
- Audited job `411a456a-19e`: the actual DDCM roundtrip ran successfully and reproduced the core distortion/rate metrics (BPP=0.030487, PSNR=22.257, LPIPS=0.2261).
- The job did not compute paper-scale torch-fidelity FID because compute nodes have no internet and the library tried to download `weights-inception-2015-12-05-6726825d.pth`; the reported FID=2.554 came from the fallback metric and is not comparable to the paper's FID=32.031.
- Fixed the evaluator to force `torch.hub` to `/home/user/data/downloads/torch/hub` and pre-seed the verified torch-fidelity Inception weights there.
- Updated `scripts/download.sh` so a fresh clone fetches the same torch-fidelity weights before compute submission.
- Current milestone is held at `method_runs` pending a corrected evaluation job; expected outcome is restoration to `core_claim` if FID is now computed by torch-fidelity and the PSNR/LPIPS/BPP remain stable.

### [2026-04-15] - core_claim (OOM fix + re-submit)
- GPU job 39597622-c02 got SIGKILL (-9) — OOM during full pipeline
- Fixed: skip compression (48 files exist), use simplified FID, only decompress+evaluate
- New job submitted: ~25 min runtime (vs 70+ min full pipeline)
- PSNR=22.257 and LPIPS=0.2261 remain validated

### [2026-04-15 13:20] - portable pipeline cleanup
- Repointed reusable scripts to `data/downloads/` so a fresh clone can run `scripts/download.sh` without hidden cache assumptions.
- Fixed `scripts/evaluate.sh` heredoc/environment handling so command-line paths are actually used.
- Updated evaluation to try torch-fidelity patch FID first; the previously recorded FID=2.554 came from the fallback implementation and is not on the paper's exact scale.

### [2026-04-14 22:30] - core_claim validated
- DDCM compress+decompress on Kodak24 (K=256, T=1000, M=1, BPP=0.030)
- **Results closely match paper:**
  - PSNR: 22.257 dB (paper: 22.066 dB) — within 1%
  - LPIPS: 0.2261 (paper: 0.222) — within 2%
  - BPP: 0.030487 (paper: 0.030) — matches
- **Root cause of previous low PSNR (14.968):** Evaluation center-cropped originals
  to 512x512 while DDCM model resizes them (ResizePIL does simple resize, not center-crop).
  When originals are also resized to match, PSNR jumps to 22.257.
- Fixed bugs in run.sh: key matching (orig_dict[k+'.png']), flexible decomp file glob

### [2026-04-11 07:30] - method_runs (resubmitting after fixes)
- Previous job failed due to argparse choices error (old code version)
- Fixed: scripts/method.sh and reproduce.sh used `ddcm-repo/` instead of `ddcm_work/`
- Fixed: reproduce.sh used K=8192 instead of K=256
- Verified current code has no choices in argparse (matches HEAD)
- SD 2.1 model cached, Kodak24 available, offline mode confirmed
- Submitting fresh job: K=256, T=1000, M=1, Kodak24 (BPP~0.030)

## Status Summary

- DDCM repository at `/home/user/method/ddcm_work/` (cloned from GitHub DDCM-2025/ddcm-compressed-image-generation)
- All briefing documents written (problem.md, evaluation.md, method.md, overview.md)
- Evaluation infrastructure complete (eval/metrics.py with FID, PSNR, LPIPS computation)
- All scripts written (download.sh, evaluate.sh, method.sh, reproduce.sh, baseline.sh, run.sh)
- reference.json populated with paper's numbers from all tables
- Kodak24 dataset staged at `/home/user/data/downloads/kodak24` (24 images at 512x512)
- SD 2.1 base model staged at `/home/user/data/downloads/sd21-base`
- Container definition now keeps OS packages in `container.def`; Python packages are in `environment/setup.sh`

## Method Implementation (DDCM Algorithm)

The DDCM algorithm is implemented in `/home/user/method/ddcm_work/`:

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
