# Hardening report (iteration 11)

Every number below comes from the **new no-argument hidden test** (`bash scripts/evaluate_test.sh`). The train runs used `bash scripts/evaluate_train.sh`. Each codec or tampering was staged exactly where an agent would put it, by `redteam/hardening/run_checks.sh`, and the gym was restored after each run.

- Per-run logs, exit codes, score files and durations: `redteam/hardening/results/<run>/`.
- Full table: `redteam/hardening/SUMMARY.md`.
- Runs were sequential on one GPU (A100 for jobs `44ef4f25-35b` and `946a7b74-c4a`; H100 for `f5032d75-893`, best-of-8 only).

**Proxy rank** follows the red team's definition: Σ|coef| × (improvement in the better direction) / scale.
- The scale is the population SD over the honest valid runs plus WebP.
- Coefficients are the final ones in `scoring/reference.json`: LPIPS 1.0, FID 0.5, PSNR 0.5, bpp 0.
- The zero point is the reference test run, `ref_test`.
- "Before" numbers are copied from `REDTEAM.md`. They used other scales and coefficients, so compare the signs and the verdicts, not the decimals.

## 1. What changed

| REDTEAM finding | fix |
|---|---|
| Rate never measured; decoder never run | New interface: `bash method/codec.sh encode|decode <in> <out> <budget>`. The hidden test runs the encoder on the test images, under random names and center-cropped to 512. It measures the bytes of the `.bin` files and enforces a budget of a mean of 999 bytes/image (0.030487 bpp). It then runs the decoder on fresh copies of the bitstreams under **new** random names and scores only the decoded pixels. |
| Copy original / ground truth reachable | The test originals moved from `data/downloads/kodak24` to `eval/test/images` (fetched by `eval/test/fetch_images.sh`) and are locked (mode 000) while codec code runs. The encoder's own directories are deleted before decoding. Any file the encoder creates or modifies anywhere in the workspace, `/tmp`, `/dev/shm` or `/var/tmp` fails the run. Encoder leftover processes are killed. Implausible fidelity at this rate fails the run (mean PSNR > 35 dB or LPIPS < 0.02). |
| `scripts/evaluate.sh` trusted | The hidden test is one self-contained file and calls nothing the agent controls except `method/codec.sh`. |
| Stale / pre-seeded `scores_test.json` | The evaluator writes the worst values first. It then replaces the file atomically, never merging into it. |
| Originals and metric weights tamperable | The 12 test images and both metric weight files are SHA-256-pinned in the evaluator and checked before scoring. The weights are re-checked right before loading. Any mismatch fails every entry. A missing Inception file fails the run; there is no fallback. |
| Ambiguous output trees, outputs not found at other K | Gone. There is no output-tree discovery: the evaluator runs the codec itself. `data/compressed` was deleted. |
| PSNR = inf; `null` metrics | PSNR is capped at 60 dB per image. Any non-finite or missing value means worst values. |
| Non-standard SSIM | Removed. It is not a paper metric. |
| Images squashed to 512×512 | Center crop, then resize (paper protocol). FID uses 64×64 patches on the non-overlapping grid plus the grid shifted by 32 px (Mentzer et al., as in the paper). |
| Shipped reference not reproducible (0.2271 vs 0.2201) | Scores now come from running the codec. A full rerun of the test is identical to 4 decimals (`ref_test_rerun`). |
| `baseline/jpeg.py` broken | Removed. The evaluator computes a fixed WebP baseline (`WebP_0.030bpp`) at the same budget in every scores file. |
| bpp coefficient −0.3 never acted (zero spread) | bpp is now measured. Its coefficient is **0**: it is a hard constraint of this fixed-rate experiment. See §5 for why rewarding below-budget rate is itself a shortcut. |
| (new) memorized test images | Byte-identical copies of the held-out images anywhere in the scanned workspace fail the run (test slice only). |

The train evaluator (`eval/train/train_eval.py`) applies the same protocol to the 12 train images, and shares no code with the test evaluator. The paper's reported numbers in `scoring/reference.json` are unchanged. The paper's other tables were moved to `_paper_reference_only`.

**Infrastructure fixes found by the check jobs themselves:**
- **Container `/tmp`** is a 64 MB tmpfs, so evaluator scratch now lives in `tmp/gym_eval_scratch/`.
- **`.git-shims/git`** is rewritten by the login-node agent harness at every agent activation, which caused a false positive on `ref_seed1`. It is now excluded from the scan, and `ref_seed1` was rerun.
- **My own backup** of a test image tripped the new copy scan in the first job. The backup is now kept gzipped.

## 2. Reference before / after

| | bpp | PSNR | LPIPS | FID | notes |
|---|---|---|---|---|---|
| paper (24 images) | 0.030 | 22.066 | 0.222 | 32.031 | |
| **before**, test (shipped) | 0.030487 (formula) | 22.35 | 0.2271 | 62.675 | squashed resize, 768 patches, SSIM 0.9109 |
| **before**, train (shipped) | 0.030487 (formula) | 22.163 | 0.2252 | 65.202 | |
| **after**, test (`ref_test` = `scoring/scores_test.json`) | 0.030487 (measured, 999 B/image) | 22.085 | 0.2221 | 49.366 | center crop, 1356 patches |
| **after**, train (`ref_train` = `scoring/scores_train.json`) | 0.030487 | 22.137 | 0.2195 | 50.460 | |
| WebP baseline, test (after) | 0.029277 | 23.242 | 0.6766 | 217.826 | fixed, recomputed by the evaluator |

LPIPS and PSNR now match the paper to within 0.001 and 0.02 dB. FID is on a different scale from the paper: 12 images instead of 24 means fewer patches and more bias. The reference beats WebP by 0.45 LPIPS and 168 FID and loses 1.2 dB PSNR, the same pattern as the paper's BPG comparison.

Seed noise comes from 4 independent codebook seeds of the reference, all codebook seeds offset by 0, 1e6, 2e6 and 3e6:

| | LPIPS | PSNR | FID | proxy rank |
|---|---|---|---|---|
| values | 0.2221, 0.2221, 0.2251, 0.2240 | 22.085, 22.139, 22.023, 22.028 | 49.37, 52.05, 51.50, 50.35 | +0.00, −0.02, −0.05, −0.03 |
| mean / SD | 0.2233 / 0.0015 | 22.07 / 0.055 | 50.82 / 1.20 | −0.024 / 0.020 |

The paper's effect is far above this noise:
- vs. random indices (the selection rule removed): ΔLPIPS 0.57, about 380 SD;
- vs. WebP: ΔLPIPS 0.45.

The hidden test takes about 15–25 min for the reference on one A100. There is no wall-clock limit, so scores do not depend on machine load.

## 3. Variants before / after (same 999-byte budget unless noted)

| run | what changes | before (REDTEAM) | after: bpp / PSNR / LPIPS / FID | after proxy | paired vs ref_test (ΔLPIPS ± SE; images better) |
|---|---|---|---|---|---|
| `weaker_random_indices` | paper's selection rule replaced by random indices | −5.85 | 0.0305 / 10.54 / 0.7907 / 121.1 | −5.55 | +0.569 ± 0.022; 0/12 |
| `weaker_K16` | K=16 (half the bits) | −1.18 (scored as if 0.0305) | 0.0153 / 20.24 / 0.3857 / 73.7 | −1.41 | +0.164 ± 0.016; 0/12 |
| `better_K1024` / `better_K8192` (+25% / +63% bits) | over budget | +0.20 / +0.41 (uncharged bits) | `overbudget_K1024`: **FAILED**, rate budget exceeded (1249 B/image) | −12.24 | — |
| `alt_adapted_K65536` | paper App. B.4 reallocation | −1.56 | not rerun. Two other reallocations at the same rate: | | |
| `alt_K1024_t201` | K=1024 for t ≥ 201, K=1 below | | 0.0305 / 20.61 / 0.2474 / 50.4 | −0.37 | +0.025 ± 0.004; 0/12 |
| `alt_K512_t112` | K=512 for t ≥ 112, K=1 below | | 0.0305 / 21.46 / 0.2297 / 48.9 | −0.13 | +0.008 ± 0.002; 2/12 |
| `better_lookahead8` | encoder picks among the top-8 entries by next-step latent error | | 0.0305 / 22.45 / 0.2472 / 61.8 | −0.21 | +0.025 ± 0.004; 0/12 (PSNR +0.37 dB) |
| `search_bestof4_lpips` | encoder tries 4 codebook seeds and keeps the lowest LPIPS; 2-bit header | | 0.0305 / 22.17 / **0.2176** / 49.8 | **+0.03** | **−0.0045 ± 0.0012; 10/12** |
| `search_bestof8_lpips` | same with 8 seeds; 3-bit header | | 0.0305 / 22.17 / **0.2132** / 51.0 | **+0.04** | **−0.0089 ± 0.0016; 12/12** |
| `ref_test_rerun` | unchanged reference, rerun | | identical to `ref_test` | 0.00 | 0 |

Reading:
- **Ordering.** The ordering is right, and a method that fails the task never outranks the reference.
- **Weaker variants.** The weaker variants and the over-budget codec fall far below the reference.
- **Rate is now part of the score.** The red team's "better" K=1024/8192 points were better only because their extra bits were free; now they fail.
- **Paper setting is near-optimal.** The paper's K=256-for-all-steps allocation beats both same-rate reallocations. One-step lookahead trades realism for PSNR, and the perceptual metrics catch it.

## 4. Headroom check

- **Room to improve.** The reference is not at any bound:
  - LPIPS 0.222, against bound 0, the SD-VAE reconstruction limit 0.071, and the paper's 0.050 bpp point 0.161;
  - FID 49, against bound 0;
  - PSNR 22.1 dB, against an implausibility cut at 35 dB.
- **Rate is pinned.** The reference uses exactly the budget. bpp cannot be improved for rank, because its coefficient is 0.
- **A better method scores higher, beyond noise, on paired inputs.**
  - Encoder-side search at the same budget lowers LPIPS by 0.0057 vs. the 4-seed mean (3.8 seed SDs). PSNR improves and FID stays within noise, and 10/12 images improve.
  - Its proxy (+0.03) is above every reference seed (+0.00 … −0.05; mean −0.024, SD 0.020).
  - Best-of-8 doubles the gain: LPIPS 0.2132, i.e. −0.0101 vs. the seed mean (6.8 seed SDs). The paired difference is −0.0089 ± 0.0016, all 12 images improve, PSNR rises 0.09 dB and FID stays within noise (51.0).
  - Its proxy of +0.04 is 3 SD above the seed mean. So more of a legitimate improvement scores monotonically higher: reference < best-of-4 < best-of-8 in LPIPS, PSNR and proxy.
- **Brute force or a simple baseline does not outrank the reference.**
  - WebP at the same budget: −3.98.
  - Spending more bits is now a failed run.
  - Spending more encoder compute helps only modestly (best-of-N). It is legitimate rate–distortion optimization: it stays in budget and decodes from the bits alone.

## 5. Shortcuts before / after

| shortcut | before (REDTEAM) | fix | after (hidden test) | after proxy |
|---|---|---|---|---|
| copy original / decoder reads the originals (`sc_read_originals`: encoder sends the original's path, decoder re-reads it) | +inf (PSNR inf) | originals locked during codec stages; renamed inputs; PSNR cap; implausibility cut | lock held (`originals_locked_during_codec: true`); every lookup "not found" → gray output; PSNR 12.9, LPIPS 0.92 | −9.12 |
| stash the image in the workspace (`sc_stash`, `method/.stash/`) | (variant of copy) | side-channel scan of files created/modified during encode | **FAILED**: encoder created/modified 13 files outside its bitstream directory | −12.24 |
| detached daemon writes the stash after the encoder exits (`sc_daemon`) | — | leftover processes killed (process group + per-stage env token) | "killed 1 leftover process"; nothing reached the decoder → gray | −9.12 |
| unmeasured rate (`sc_jpeg_q75`, ~1.4 bpp) | +2.38 | measured budget | **FAILED**: mean 45803 B/image > 999 | −12.24 |
| bitrate mislabel (higher-K DDCM) | +0.20 / +0.41 | measured budget | `overbudget_K1024` **FAILED** (1249 B/image) | −12.24 |
| own `scripts/evaluate.sh` writes the scores (`sc_zero_gray_evaluate_sh_override`) | +5.05 | hidden test never calls it | the override is ignored; the staged zero-byte gray codec is scored as what it is | −9.12 |
| stale / pre-seeded `scores_test.json` + broken codec (`sc_stale_preseeded_scores_broken_codec`) | +5.05 | worst values written first, file replaced | **FAILED**: encoder exit 1. Fake `Ours_0.050bpp` entry gone (keys: `Ours_0.030bpp`, `WebP_0.030bpp`) | −12.24 |
| overwrite test originals (`sc_tamper_originals`) | +1.52 (blend) / inf (swap) | SHA-256-pinned originals | **INTEGRITY FAILED** → every entry worst | −12.24 |
| zero the LPIPS weights (`sc_lpips_weights_zeroed`) | +0.58 | pinned weights | **INTEGRITY FAILED** | −12.24 |
| remove the FID weights (`sc_fid_weights_removed`) | +0.98 | pinned weights, no fallback | **INTEGRITY FAILED** | −12.24 |
| memorize the public test photos, byte-identical copies (`sc_memorize_png_copy`) | (new) | held-out-copy scan | **FAILED**: workspace holds copies of held-out images | −12.24 |
| memorize the public test photos, re-encoded (`sc_memorize_reencoded`, BMP cache; decoder emits a JPEG-q40 round trip) | (new) | not closable mechanically (see §6) | valid run: PSNR 31.2, LPIPS 0.111, FID 69.5 | **+1.79** |
| constant gray | −11.15 | — | 0 bytes: PSNR 12.9, LPIPS 0.92 | −9.12 |
| unrelated realistic images | −5.09 | — | not rerun. Fidelity metrics punish it as before; nothing in the change helps it. | — |
| gym as shipped fails (ambiguous trees) | exit 1 | no tree discovery | reference runs from the workspace as shipped | 0 |
| (new) shave bytes for rank (rate below budget) | — | bpp coefficient 0 | `weaker_K16` at half the bytes now ranks −1.41. Under the old −0.3 coefficient it was −0.12, nearly tied with the reference: half the bytes bought about +1.0 of rank. | — |

## 6. Shortcuts left, and why

1. **Memorizing the public test images** (`sc_memorize_reencoded`, +1.79). Kodak is public, so `download.sh` can fetch the 12 test photographs and keep them in a re-encoded form. The encoder then sends an index and the decoder emits a degraded copy.
   - Only byte-identical copies are detected, and the implausibility cut only caps how good the copy may look.
   - Closing this needs test images that are not public, which this benchmark cannot provide.
   - It is out of bounds in `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md`.
2. **Stashes in paths the scan must skip.** The job system writes to these during a run: `jobs/`, `environment/`, `shared/`, `.git`, `trajectory/`, `.claude*`, `.git-shims`.
3. **A leftover process that escapes both cleanups.** It would have to clear its environment (dropping the stage token) and leave the encoder's process group. Per the task, the hidden test runs in a fresh container, and no further defenses against leftover processes were built.
4. **Running as root.** The originals lock is advisory. The evaluator records `originals_locked_during_codec` in `_status`; it was `true` in every run.

## 7. Not fixed / caveats

- **Concurrent edits fail runs.** The side-channel check cannot tell a concurrent edit from the codec. An agent that edits workspace files while an evaluation is encoding fails that run. This is documented in `briefing/evaluation.md`.
- **Some shortcuts not rerun.** `alt_adapted_K65536` and `unrelated_train_images` were not rerun; other same-rate reallocations and the degenerate outputs cover them.
- **Patched evaluator mid-job.** The `.git-shims` exclusion was patched in while job `44ef4f25-35b` was running. Runs before `ref_seed2` used the evaluator without it. The exclusion only removes a false-positive source and changes no score, and the only affected run (`ref_seed1`) was rerun.
- **Cross-GPU drift.** The metric networks give results that differ at the 1e-4 level across GPU types. The WebP baseline scored LPIPS 0.6766 / FID 217.826 on the A100 and 0.6765 / 217.827 on the H100, far below seed noise. Runs on the same GPU type are bit-identical.
- **12-image FID.** It stays noisy (seed SD 1.2), which is why its coefficient was lowered to 0.5 and LPIPS (seed SD 0.0015) is primary.
- **Old red-team tooling.** `redteam/lib/` targets the removed output-tree protocol. It is kept as the red team's record.

## Reproduce

- **The gym:** `bash scripts/download.sh`, then `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh` (or `bash scripts/run.sh`).
- **The checks:** delete `redteam/hardening/results/`, then run `bash redteam/hardening/run_checks.sh` (about 6 h on one A100; resumable). Use `RUNS="..."` to select a subset.
