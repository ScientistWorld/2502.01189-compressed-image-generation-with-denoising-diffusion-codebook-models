# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-16 13:40] - core_claim_plus
- Completed final verification and kept the milestone at `core_claim_plus`.
- Fixed the Kodak24 download source after URL checks found six 404s in the previous mirror.
- Removed generated scheduler logs from git tracking and documented the remaining active gym limitation: scoring is focused on Kodak24 low-rate compression.
- `python3 validate.py --compare` and shell syntax checks pass.

### [2026-04-16 13:24] - core_claim_plus
- Re-audited the implementation against the paper's DDCM algorithm and kept the current milestone unchanged.
- `python3 validate.py --compare` passes locally after checking scoring, train/test split files, import separation, and shared-path portability.
- Untracked generated `data/compressed/` image outputs from git while preserving working copies for the next compute-side validation job.
- Submitting a CPU test job to verify the reusable evaluator and train/test scoring scripts in the managed container.

### [2026-04-16 07:46] - core_claim_plus
- Completed final verification without changing the milestone.
- Confirmed the active gym contract is the Kodak24 low-rate compression experiment in `scoring/scores.json`, with a higher-bitrate Kodak24 sweep documented as exploratory evidence.
- Revalidated scoring structure, train/test files, import separation, split independence, and shared-path checks with `python3 validate.py --compare`.

### [2026-04-16 07:43] - core_claim_plus
- Audited the current implementation and previous results with a subagent; the core DDCM compression reproduction remains valid at `core_claim_plus`.
- Refactored evaluation so the reusable evaluator lives in `eval/compression_eval.py` and `scripts/evaluate.sh` is only a wrapper.
- Prepared a CPU test job to verify the refactored evaluator and train/test scoring inside the managed environment.

### [2026-04-16 05:39] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Fixed from-scratch-facing documentation so `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` describe the task and metrics without leaking the paper method.
- Rechecked URL accessibility, split independence, import separation, shared-path portability, and `python3 validate.py --compare`; all checks pass.

### [2026-04-16 05:05] - core_claim_plus
- Job `1c24317a-07f` completed the resumed K=1024 Kodak24 DDCM run and evaluated all 24 images.
- Additional setting result: BPP 0.038109, PSNR 22.653, LPIPS 0.1949, FID 39.948. This improves PSNR, LPIPS, and FID over the verified K=256 result while using a higher bitrate, matching the expected DDCM rate-quality trend.
- Kept `scoring/scores.json` limited to paper-reference method keys so `validate.py --compare` passes; stored the non-reference K=1024 sweep in `scoring/exploratory_scores.json`.

### [2026-04-16 04:42] - core_claim
- Job `180b9ba5-755` timed out after partially completing the K=1024 Kodak24 expansion: 21 of 24 compressed bitstreams exist, but no K=1024 evaluation score was produced.
- Added resumability to compression and decompression so the next job skips completed files and finishes the incomplete K=1024 setting.
- Current verified milestone remains `core_claim`; the follow-up job is a continuation toward `core_claim_plus`.

### [2026-04-16 03:36] - core_claim
- Audited the existing workspace after the milestone reset and confirmed the reproduced K=256 Kodak24 result still passes `validate.py --compare`.
- Fixed the evaluation script so reproduced BPP and method keys are computed from the actual K/T/M/C settings instead of hardcoded to the minimum K=256 run.
- Prepared a follow-up K=1024 Kodak24 DDCM job to add another compression setting; current verified milestone remains `core_claim` until that job finishes.

### [2026-04-16 03:55] - core_claim
- Confirmed the corrected offline Kodak24 evaluation job completed successfully on compute nodes.
- Reproduced the DDCM low-rate Kodak24 setting with BPP 0.030487, PSNR 22.197, LPIPS 0.2219, and FID 41.537.
- PSNR and LPIPS match the paper's 0.030 BPP result closely; FID remains worse than the paper's 32.031 but is on the same patch-FID evaluation path and remains in the range of low-rate perceptual baselines.
- Made the single-entry initial codebook for x_T explicit in the implementation so compression/decompression follows the paper's K=1 C_{T+1} convention.

### [2026-04-15 13:25] - method_runs
- Audited the prior `core_claim` run and confirmed the DDCM method executed end-to-end on Kodak24 with BPP 0.030487, PSNR 22.257, and LPIPS 0.2261.
- Found the FID score was produced by a fallback after `torch-fidelity` attempted a compute-node download, so the paper-scale FID evidence still needs a corrected offline rerun.
- Cached the verified torch-fidelity Inception weights and patched `scripts/evaluate.sh` plus `scripts/download.sh` to use them offline.
- Fixed the container build by removing pip installation from `container.def`; Python package setup now stays in `environment/setup.sh`.

### [2026-04-15 13:20] - core_claim
- Existing DDCM Kodak24 low-rate run produced BPP 0.030487, PSNR 22.257, LPIPS 0.2261.
- Portable scripts now rerun the same K=256, T=1000, M=1 setting from `data/downloads`.

### [2026-04-23] - core_claim_plus (final verification)
- Verified workspace at `core_claim_plus` during final verification pass.
- All URLs confirmed (Kodak24, HuggingFace SD 2.1, torchvision Inception, torch-fidelity weights).
- `python3 validate.py` passes all checks. Train/test split clean. Import separation verified.
- No shared/ references, no eval-from-method imports, no paper-deviation metrics.
- Ready for gym use.

## Stop Justification
- Completed at milestone `core_claim_plus`.
