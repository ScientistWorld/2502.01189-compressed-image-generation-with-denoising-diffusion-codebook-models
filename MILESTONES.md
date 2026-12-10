# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-10] - core_claim_plus (hardening, iteration 11)
- Rebuilt the hidden test around a codec interface: rate measured from bitstreams against a 999-byte/image budget, decoder fed only renamed bitstreams, originals locked and SHA-pinned, side-channel scan, fixed WebP baseline, worst-value pre-write. Train evaluator mirrors it.
- Reference through the new no-argument hidden test: test LPIPS 0.2221 / PSNR 22.085 / FID 49.37 (paper 0.222 / 22.066); train 0.2195 / 22.137 / 50.46. 4-seed LPIPS SD 0.0015.
- All red-team shortcuts now fail or score far below the reference except memorizing the public test photos in re-encoded form (documented). Details in HARDENING.md.

### [2026-05-15 17:19] - core_claim_plus
- Completed final gym verification without lowering the milestone.
- Confirmed method-agnostic documentation, scoring files, download URLs, train/test artifacts, and import separation are usable for future scientist agents.
- Final limitation remains breadth: active scoring covers Kodak24 low-rate compression, with additional paper tables preserved as reference-only expansion targets.

### [2026-05-15 17:12] - core_claim_plus
- Rechecked the existing DDCM reproduction and confirmed active validation still passes at `core_claim_plus`.
- Fixed `scripts/download.sh` so it can install the Hugging Face downloader helper under externally managed Python environments and repopulate `data/downloads/sd21-base`.
- Prepared a single-GPU K=2048/T=1000 Kodak24 DDCM run to add another exploratory rate-quality point; milestone remains unchanged until the job completes.

### [2026-05-15 16:28] - core_claim_plus
- CPU validation job `aff11a55-fba` completed successfully with exit code 0.
- Refreshed active Kodak24 DDCM scores inside the managed container: BPP=0.030487, PSNR=22.257, SSIM=0.8960, LPIPS=0.2261, FID=41.860.
- Refreshed train/test split scores and validated both split score files against `scoring/reference.json`.
- Local `python3 validate.py --compare` passes after the job. The reproduction remains at `core_claim_plus`.

### [2026-05-15 16:36] - core_claim_plus
- Removed generated split score artifacts from the design workspace so `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` produce them during runner validation.
- Added explicit ignore rules for `scoring/scores_train.json` and `scoring/scores_test.json`.
- The active full-score artifact remains `scoring/scores.json`; split evaluation entrypoints remain available for train/test validation.

### [2026-05-15 16:16] - core_claim_plus
- Rechecked the active workspace against the paper summary and confirmed the implementation remains the paper's latent DDCM compression algorithm: fixed Gaussian codebooks, residual dot-product index selection, binary bitstreams, and deterministic decompression replay.
- Ran local `python3 validate.py --compare`; the scored Kodak24 low-rate result remains valid against the paper's `Ours_0.030bpp` reference entry.
- Verified shell/Python syntax for the method, evaluation, baseline, download, and submission scripts.
- Prepared a CPU-only validation job over the existing 24 Kodak24 decompressions to refresh full/train/test score files in the managed container.

### [2026-05-15 16:30] - core_claim_plus
- Audited the existing DDCM reproduction after reactivation.
- Confirmed the method implementation uses the paper's latent DDCM compression procedure: fixed seeded Gaussian codebooks per timestep, residual dot-product index selection, deterministic bitstream replay, and SD 2.1 VAE latent encode/decode.
- Restored Kodak24 originals under `data/downloads/kodak24` for offline compute-node evaluation.
- Moved Python dependency installation back into `environment/setup.sh` and kept `environment/container.def` to OS-level packages only.
- Prepared a CPU validation job to refresh full/train/test scores from the existing DDCM reconstructions.

### [2026-04-16 05:05] - core_claim_plus
- Completed an additional K=1024 Kodak24 DDCM setting.
- The higher-codebook run improved PSNR, LPIPS, and FID over the K=256 low-rate run at a higher bitrate, supporting the paper's rate-quality behavior beyond the minimum core setting.

### [2026-04-15 13:20] - core_claim
- Reproduced Kodak24 low-rate DDCM compression with K=256, T=1000, M=1.
- Reproduced BPP, PSNR, and LPIPS close to the paper's low-rate Kodak24 numbers; FID remained worse than the paper but better than several low-rate perceptual baselines.

### [2026-04-11 07:30] - method_runs
- Implemented and executed the paper's DDCM compression loop end-to-end on Kodak24.
- Verified compression writes image-specific noise-index bitstreams and decompression replays those indices.
