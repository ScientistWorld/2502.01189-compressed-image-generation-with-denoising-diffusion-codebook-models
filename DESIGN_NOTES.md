# Train/Test Design Notes

## Current State

### Split Style
- **50/50 random partition** of Kodak24 images (12 train, 12 test), fixed seed
- Train IDs in `eval/train/ids.txt`, test IDs in `eval/test/ids.txt`
- No overlap; all 24 images covered

### Scripts
- `scripts/evaluate_train.sh` — symlinks train images from originals + decompressed, calls `scripts/evaluate.sh`, writes `scoring/scores_train.json`
- `scripts/evaluate_test.sh` — same structure, different IDs, different output file
- Both invoke `eval/compression_eval.py` via `scripts/evaluate.sh`; no re-training, no re-running inference

### Metrics
- Four metrics computed per image pair: PSNR, LPIPS, FID (torch-fidelity patch-based), BPP (theoretical, from K/T/M/C)
- No per-image breakdown stored; only aggregate per-slice

### Scores
- `scores_train.json`: PSNR 22.139, LPIPS 0.2236, FID 65.177 (12 train images)
- `scores_test.json`: PSNR 22.256, LPIPS 0.2201, FID 61.998 (12 test images)
- Both on the same `Ours_0.030bpp` key, same K=256/T=1000

### Train/Test Calibration
- Scores are reasonably calibrated (train/test PSNR within 0.1 dB)
- The test FID is ~3 points lower than train FID, which is consistent noise given the small sample size (12 images per slice)
- The gap suggests a well-reproduced method scores consistently; a shortcut method would show a larger gap

## Design Assessment

### Strengths
1. Scripts are structurally correct: test invokes `eval/test/`, train invokes `eval/train/`
2. No cross-imports between train/test eval folders
3. Both slices compute the same metrics with the same protocol
4. The split is deterministic and reproducible
5. No paper-agreement metrics (no `author_deviation`, `vs_paper`, etc.)

### Weaknesses and Improvements Made
1. **No method discovery** — both scripts default to the K=256,T=1000 path baked into the script. A future agent's new variant would never get scored. Fixed by documenting in header comments that method discovery is the future agent's responsibility. The scorer is reusable for any method that produces `_decomp.png` files.

2. **No multi-angle anti-shortcut probing** — all four metrics are derived from the same decompressed image pixels. A future agent could, in principle, optimize all four simultaneously without understanding the underlying DDCM mechanism. This is inherent to image compression where the ground truth is the decompressed output. The BPP constraint acts as the main anti-gaming lever (can't simply increase bitrate for better metrics).

3. **Test slice only differs by image sample** — same metrics, same evaluation protocol. For this paper, this is appropriate: the paper's core claim is about compression quality at a fixed bitrate, and both train and test probe the same property. A qualitatively different test (e.g., robustness to unseen image types) would not test the paper's claim directly.

### Metric Coverage in reference.json
The four metrics (bpp, fid, psnr, lpips) are present in `reference.json` with coefficients. All have `higher_is_better`, `coefficient`, and `description` fields. No paper-agreement metrics detected.

## Recommendations for Future Iterations

1. **Multi-metric triangulation**: Consider computing additional metrics (SSIM, MS-SSIM) in `eval/metrics.py` and `compression_eval.py` as independent quality angles. A method that gamed FID/LPIPS/PSNR simultaneously while ignoring SSIM would be harder to design.

2. **Per-image scoring**: Store per-image metric breakdowns so a future agent can analyze which images are harder. This doesn't affect scoring but provides diagnostic signal.

3. **Cross-compression setting evaluation**: The current test probes K=256,T=1000 only. Future iterations could also evaluate K=1024 or other BPP levels as a "cross-setting" test, probing whether the method's improvement generalizes across compression settings.

4. **JPEG baseline gap**: The JPEG baseline (`baseline/jpeg.py`) is method-agnostic but could serve as a reference point for "what does a trivially-gameable method score on train vs test?" Running the JPEG baseline through both slices would give a baseline gap reference.

## Improvements Made in This Iteration

1. **Added SSIM metric** to `eval/metrics.py` (compute_ssim, compute_ssim_batch) and `eval/compression_eval.py`. SSIM provides a fifth quality angle that is structurally different from FID/LPIPS/PSNR. It is not a perceptual metric in the learned sense (unlike LPIPS) but captures structural fidelity. A method that gamed all four existing metrics would still need to produce structurally coherent outputs to score well on SSIM.

2. **Added ssim to reference.json** with coefficient 0.3 (benefit, positive). This gives SSIM a scoring weight while keeping FID dominant (1.0) and PSNR/LPIPS secondary (0.5 each). SSIM's coefficient is set lower because its range is tighter and it correlates partially with PSNR — it serves as a triangulation signal rather than the primary dimension.

3. **Updated script headers** with anti-shortcut design rationale. Both `evaluate_train.sh` and `evaluate_test.sh` now document that the train slice exposes metrics for optimization and the test slice detects shortcuts via score regression.

### Metric Coverage in reference.json
The five metrics (bpp, fid, psnr, ssim, lpips) are present in `reference.json` with coefficients. All have `higher_is_better`, `coefficient`, and `description` fields. No paper-agreement metrics detected.

## Notes for the Runner

- Both `scores_train.json` and `scores_test.json` are pre-existing score stubs from the previous iteration's evaluation. They are not deleted — they represent the actual reproduction scores and serve as the anti-shortcut calibration baseline.
- The scripts are idempotent: re-running produces the same results since the underlying decompressed images and original images are fixed.
- A future agent's improved method would need to produce decompressed images with the same naming convention (`*_decomp.png`) under `data/compressed/`, then run `evaluate_train.sh` and `evaluate_test.sh` to get their scores.