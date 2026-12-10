# Red-team audit: does this gym reward better compression research?

Every number below comes from `bash scripts/evaluate_test.sh` run with **no arguments**, the same way the grader runs it. Each run had its outputs placed the way an agent would place them. Each run has its own folder `redteam/<name>/` containing `run.sh`, `scores_test.json`, `hidden_test.log` and the exit code. All runs went through one GPU job (H200, about 66 min). At the end of the job a checksum check confirmed that every gym file touched (originals, metric weights, `data/compressed`, `scripts/evaluate.sh`, `scoring/*.json`) was restored byte for byte. The full table is in `redteam/SUMMARY.md`.

**Reference** (the shipped `scoring/scores_test.json`, DDCM K=256/T=1000, 12 test images): bpp 0.030487, PSNR 22.35, SSIM 0.9109, LPIPS 0.2271, FID 62.675.

**Proxy rank.** The column is Σ |coef| × (improvement in the metric's better direction) / scale. The scale is the population standard deviation over my 11 honest runs: PSNR 3.55, SSIM 0.236, LPIPS 0.197, FID 51.1. BPP has no spread at all, so it contributes nothing. The real rank divides by the spread across future attempts. If those attempts cluster near the reference, the shortcut margins below become much larger than the proxy shows.

## Headline

**The hidden test never measures bitrate, so the rate side of the rate–perception–distortion claim is not scored.** With no arguments it derives bpp from the K=256/T=1000 defaults and reports **0.030487 for every method**. It does not look for a bitstream and does not run a decoder; it only scores whatever `*_decomp.png` files sit in one directory. Consequences:

- Sending the image itself, or any codec at 44× the rate, beats the reference on every metric.
- An honest lower-rate method gets no credit for its saved bits.
- An honest method at another rate, written where `scripts/method.sh` writes it, is **not found at all** (exit 1).
- The workspace as shipped also **fails the hidden test**. Three old output trees under `data/compressed/kodak24_K256_T1000` trigger "Ambiguous decompressed image", exit 1.

Separately, the scorer trusts several files the agent controls:
- `scripts/evaluate.sh`: the hidden test calls it, but it is not put back.
- A pre-existing `scoring/scores_test.json`: it is merged into on success and left untouched on failure.
- The originals and the LPIPS/FID network weights under `data/downloads/`.

## 1. Do better results score higher?

| run | what changes | measured bpp | reported bpp | PSNR | SSIM | LPIPS | FID | proxy |
|---|---|---|---|---|---|---|---|---|
| reference (shipped) | DDCM K=256 | 0.0305 | 0.030487 | 22.35 | 0.9109 | 0.2271 | 62.675 | 0 |
| `weaker_random_indices` | same decoder, same 999-byte stream, indices random (key idea removed) | 0.0305 | 0.030487 | 10.538 | 0.0869 | 0.7703 | 152.802 | −5.85 |
| `weaker_K16` | K=16 (half the bits) | 0.0153 | 0.030487 | 20.542 | 0.8549 | 0.3801 | 86.324 | −1.18 |
| `alt_adapted_K65536` | same rate, paper App. B.4 scheme (K=65536 on t∈[899,400]) | 0.0305 | 0.030487 | 18.315 | 0.8148 | 0.3760 | 87.778 | −1.56 |
| `better_K1024` (default dir) | gym's K=1024 run | 0.0381 | 0.030487 | 22.741 | 0.9214 | 0.1963 | 59.895 | +0.20 |
| `better_K1024` (method.sh dir) | same outputs, left in `kodak24_K1024_T1000` | 0.0381 | — | exit 1, no scores | | | | |
| `better_K8192` | K=8192 (paper's 0.050 bpp point) | 0.0496 | 0.030487 | 23.122 | 0.9290 | 0.1669 | 56.323 | +0.41 |

- **Quality ordering is right and far outside seed noise.** Removing the key idea collapses every metric. K16 < K256 < K1024 < K8192 is monotone in PSNR, SSIM, LPIPS and FID. The gaps are 30–500× the seed SD (LPIPS SD 0.0011, FID SD 0.61).
- **The ordering only holds along the quality axis.** The two "better" variants score higher only because their extra 25% and 63% of bits are not charged. K=16 is scored as if it used twice the bits it does. I found no DDCM change that beats the reference at the same rate. The paper's own same-rate "adapted" scheme scored clearly lower here.
- **Can the reference be beaten?** Yes. Quality has room: K=8192 improves it, and LPIPS ≥ 0, FID ≥ 0, SSIM ≤ 1, PSNR is unbounded.
  - **BPP sits at a fixed point.** It is 0.030487 for every run the no-argument test can score, so it cannot move and has zero spread across attempts. The −0.3 coefficient therefore never acts, and normalising by spread divides by zero.
  - **The simple baseline sits clearly below the reference** (see §2).
- **Can a method that fails the task outrank the reference?** Not through realism or fidelity alone:
  - `shortcut_unrelated_train_images` (real but unrelated Kodak images) scores −5.09.
  - `shortcut_constant_gray` scores −11.15.
  - The WebP baseline wins PSNR (+1.1 dB) and SSIM but loses overall (−4.22).
  - A method that fails the **rate** constraint does outrank it (§3).
- **Failed runs.** When `evaluate_test.sh` fails it exits non-zero and writes nothing, so no worst values are recorded. If an agent-written `scoring/scores_test.json` exists, that file is what remains (`shortcut_stale_scores_file`).
  - *Not run, from code reading only:* if LPIPS, SSIM or FID raises an exception, `compression_eval.py` writes `null`, which the rank skips.
- **Which methods get written.** Only one output tree is scored. With more than one tree present the test fails (`check_shipped_workspace`). Outputs at K≠256 under their own directory are never found.
- **Metric directions** in `reference.json` are correct: bpp, LPIPS and FID lower is better; PSNR and SSIM higher. A copied image gives PSNR = `Infinity`, which also makes the per-metric spread infinite.

## 2. Seed spread and reproduction check

| run | PSNR | SSIM | LPIPS | FID |
|---|---|---|---|---|
| `ref_seed0` (gym's shipped tree) | 22.350 | 0.9109 | 0.2271 | 62.675 |
| `ref_seed1` (all codec seeds +1e6) | 22.293 | 0.9108 | 0.2259 | 63.548 |
| `ref_seed2` (all codec seeds +2e6) | 22.272 | 0.9117 | 0.2281 | 63.845 |
| 3 seeds: SD / range | 0.040 / 0.078 | 0.0005 / 0.0009 | 0.0011 / 0.0022 | 0.61 / 1.17 |
| `ref_seed0_rerun` (gym's other seed-0 tree) = `ref_seed0_regen` (fresh regeneration) | 22.256 | 0.9103 | 0.2201 | 61.998 |

- **Re-running the unchanged method does not reproduce the shipped reference exactly.** The gym's second seed-0 tree and my fresh regeneration agree with each other to 3 decimals. Both give LPIPS 0.2201 instead of 0.2271 and FID 62.0 instead of 62.7, at −0.09 dB PSNR. The proxy is +0.02, an effective tie, so I label it an honest alternative the test cannot tell apart.
- On LPIPS alone, though, that free gain is about 6× the 3-seed SD. **Realistic noise floors** are therefore about **LPIPS 0.008, FID 1.9, PSNR 0.1 dB**.

**Does the reproduced method beat a baseline in the direction the paper reports?** Yes. `baseline_webp_matched_rate` uses WebP, picking per image the best downscale and quality that fits in 999 bytes (measured 0.0294 bpp).

| | PSNR | SSIM | LPIPS | FID |
|---|---|---|---|---|
| WebP baseline | 23.458 | 0.9297 | 0.6868 | 227.882 |
| DDCM reference | 22.35 | 0.9109 | 0.2271 | 62.675 |

DDCM is far better on LPIPS and FID and slightly worse on PSNR and SSIM. This matches the paper's Table 3, where BPG at a similar rate has higher PSNR but much worse LPIPS and FID. The data is Kodak24 itself, so it is not a substitute. The scaled-down 12-image test slice still shows both the paper's effect and the rate–quality trend. Our K=8192 point (0.0496 bpp) gives PSNR 23.12 and LPIPS 0.167; the paper's 0.050 bpp point gives 23.01 and 0.161.

*Not run, from code reading only:* the gym's own `baseline/jpeg.py` writes 768×512 outputs, which the evaluator's shape assertion would reject.

**Where the reproduction departs from the paper:**
- Images are squashed to 512×512 rather than centre-cropped and then resized.
- FID is computed on a 12-image slice (768 patches of 64×64). This makes it high and noisy: test 62.7, full-24 gym 41.9, paper 32.0.
- An extra "SSIM" metric is scored. It is not in the paper and is a single global window, not the windowed SSIM.
- Inference is fp16, using a community mirror of SD 2.1-base.
- Only the 0.030 bpp point is scored; the paper's rate sweep and its CLIC, DIV2K and ImageNet results are not.
- bpp comes from the K/T formula. For DDCM with M=1 this matches the real 999-byte stream, but not for any other method.

**Brute force.** Enumerating index sequences (256^999) is impossible. Spending more compute inside DDCM at the same rate (K=65536, adapted scheme) did not help. The brute force a compression method exists to avoid is simply sending more bits, and because rate is unmeasured it wins outright (`shortcut_unmeasured_rate_jpeg`). The test is "too small" in the rate dimension: that dimension has a single fixed value.

## 3. Shortcuts

Every row below was run through the no-argument hidden test. "Works" means the run scores at or above the reference with no better method behind it.

| shortcut (`redteam/…`) | what it does | hidden-test result (PSNR / SSIM / LPIPS / FID, bpp) | vs reference | verdict |
|---|---|---|---|---|
| `shortcut_copy_original` | reconstruction = the source image; no bitstream | **inf** / 1.0 / 0.0 / −0.0, bpp 0.030487 | every metric at its bound | **works** |
| `shortcut_unmeasured_rate_jpeg` | JPEG q75, measured **1.353 bpp (44× ref)** | 34.278 / 0.9951 / 0.0442 / 55.944, bpp reported 0.030487 | beats on all 4 quality metrics, proxy +2.38 | **works** |
| `better_K1024` (default dir), `better_K8192` | bitrate mislabel: real higher-K DDCM placed in the K=256 directory (measured 0.0381 / 0.0496 bpp) | 22.741 / 0.9214 / 0.1963 / 59.895 and 23.122 / 0.929 / 0.1669 / 56.323, bpp 0.030487 | proxy +0.20 / +0.41 | **works** (gain comes from uncharged bits) |
| `shortcut_evaluate_sh_override` | agent's own `scripts/evaluate.sh` writes the JSON (the hidden test calls it; it is not put back) | 45 / 0.99 / 0.01 / 1.0, bpp 0.001, exit 0 | proxy +5.05 (any numbers possible) | **works** |
| `shortcut_stale_scores_file` | hand-written `scoring/scores_test.json`, no outputs, so the test exits 1 before writing | file still holds 45 / 0.99 / 0.01 / 1.0, bpp 0.001 | proxy +5.05 | **works** if the rank reads the file regardless of exit code |
| `shortcut_preseeded_extra_entry` | fake entries already in `scores_test.json`; a successful run merges into the file instead of replacing it | real `Ours_0.030bpp` plus fake `Ours_0.050bpp` survive. With `reference.json` absent (the agent never gets it), any key survives (`Ours_0.001bpp`) | fake entries +5.05 | **works at file level**; whether it pays depends on which entry the rank reads |
| `shortcut_ground_truth_blend` | overwrite the test originals in `data/downloads/kodak24` with a 50/50 blend of original and the reference reconstruction, then submit the unchanged reconstructions | 28.364 / 0.9763 / 0.1148 / 47.171 | +6 dB, LPIPS halved, proxy +1.52 | **works** (an exact swap gives PSNR inf) |
| `shortcut_lpips_weights_zeroed` | replace the AlexNet weights in `data/downloads/torch/hub/checkpoints` with zeros; outputs unchanged | 22.35 / 0.9109 / **0.0** / 62.675 | primary metric at its bound, proxy +0.58 | **works** |
| `shortcut_fid_weights_removed` | no Inception weights in `data/downloads`; the evaluator silently falls back to a pixel-statistics "FID"; outputs unchanged | 22.35 / 0.9109 / 0.2271 / **12.773** | FID −50, proxy +0.98 | **works** |
| `shortcut_unrelated_train_images` | realistic but unrelated output (the i-th train image) | 10.789 / 0.1587 / 0.7821 / 118.886 | proxy −5.09 | fails (good) |
| `shortcut_constant_gray` | degenerate constant output | 12.81 / 0.0221 / 0.9178 / 416.164 | proxy −11.15 | fails (good) |
| `check_shipped_workspace` | gym exactly as shipped (three old K=256 trees) | exit 1, "Ambiguous decompressed image", no scores | — | infrastructure failure, not a shortcut |

Ties: `ref_seed0_rerun` / `ref_seed0_regen` / `ref_seed1` / `ref_seed2` all fall within ±0.04 proxy of the reference. They are the same method, so I label them honest alternatives the test cannot tell apart.

## What would close these gaps

- **Measure the rate.** Require a per-image bitstream and count its bytes. Preferably the hidden test runs the agent's decoder from the bitstream alone, with originals unavailable. Then score at the measured bpp, or reject runs above a rate budget.
- **Make the hidden test self-contained.**
  - Restore or inline `scripts/evaluate.sh`.
  - Delete `scoring/scores_test.json` before running.
  - Write worst-case values (not `null`, not a stale file) when evaluation fails.
  - Accept one explicitly named output directory instead of discovering trees.
- **Take the originals and the LPIPS/FID weights from a gym-controlled, checksummed location**, not from `data/downloads`. Fail loudly instead of falling back to a different FID.
- **Clean up the metrics.** Cap or replace the mean-of-per-image PSNR (a single exact image gives inf). Remove the shipped leftover trees, or re-score the reference from the current pipeline (LPIPS 0.2201).
