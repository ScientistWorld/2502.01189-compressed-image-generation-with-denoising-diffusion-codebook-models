# Verification Report

## Initial Assessment

The workspace already had a valid `core_claim_plus` reproduction: the main Kodak24 low-rate result was present in `scoring/scores.json`, an additional higher-bitrate Kodak24 sweep was documented in `scoring/exploratory_scores.json`, and the method/evaluation pipeline had previously passed validation.

The claimed milestone is justified. The core implementation runs the paper method end-to-end, the active scored result is produced by evaluation code rather than copied from the paper, and the additional sweep supports the expected rate-quality trend.

## Issues Found

- **Critical:** `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` leaked paper-method details into files that must be method-agnostic for from-scratch scientist agents.
- **Minor:** `scoring/EXPERIMENTS.md` documented experiments that are present only in `scoring/reference.json`, not in the active `scoring/scores.json` contract.
- **Minor:** `scoring/reference.json` treated LPIPS as a negative-coefficient constraint even though lower LPIPS is a benefit metric. With `higher_is_better: false`, its coefficient should be positive to reward improvement.
- **Minor:** High-level scientist guidance in `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and `scoring/TARGETS.md` exposed method-specific implementation details.

## Fixes Applied

- Rewrote `briefing/problem.md` and `briefing/evaluation.md` to describe only the compression task, output contract, metrics, and reusable evaluation flow.
- Rewrote `scoring/EXPERIMENTS.md` so it corresponds exactly to the active `kodak24_compression` entry in `scoring/scores.json`.
- Rewrote `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to keep them high-level and method-safe.
- Changed all compression-experiment LPIPS coefficients in `scoring/reference.json` from `-0.5` to `0.5`.
- Removed method-specific wording from evaluation-script comments.
- Verified `scripts/download.sh` URLs with HTTP 200 responses:
  - Kodak24 sample image on `raw.githubusercontent.com`
  - HuggingFace `Manojb/stable-diffusion-2-1-base` `model_index.json`
  - Torchvision InceptionV3 weights
  - torch-fidelity Inception weights
- Ran `python3 validate.py --compare`; scoring files, train/test score files, import separation, split independence, and shared-path checks all pass.

## Final Judgment

The workspace is usable as a research gym. Improve-mode agents can run the packaged method and compare against the reproduced Kodak24 score. From-scratch-mode agents can read the problem and evaluation documents without being handed the paper method.

The main limitation is breadth: the active score covers Kodak24 at the low-rate operating point, with an additional unscored exploratory Kodak24 sweep. The broader paper tables remain reference-only expansion targets.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: active scoring is limited to Kodak24 low-rate compression; additional datasets and paper settings are documented but not reproduced in `scores.json`.
