# Train/Test Design Notes

These notes cover the hardening iteration. Details and measured numbers are in `HARDENING.md`.

## Current Design

- **Split.** Kodak24 is split deterministically 12/12. Train images are `data/downloads/kodak24`, ids in `eval/train/ids.txt`. Test images are `eval/test/images`, ids in `eval/test/ids.txt`, and are fetched by `eval/test/fetch_images.sh`. Every image is SHA-256-pinned inside its evaluator.
- **Interface.** Both slices run the submitted codec through the same interface:
  - `bash method/codec.sh encode|decode <in> <out> <budget_bytes>`
  - The rate is measured from the `.bin` bytes against a budget of a mean of 999 bytes per image.
  - The decoder sees only the bitstreams, under new random names.
- **Self-contained evaluators.** `eval/train/train_eval.py` and `eval/test/hidden_test.py` share no code. Each one:
  - fixes the metrics (LPIPS AlexNet v0.1, 64×64 patch FID, PSNR) and verifies the metric weights by hash;
  - computes a fixed WebP baseline at the same budget;
  - writes worst values before running anything;
  - rejects implausible values.
- **Test-only checks.**
  - Byte-identical copies of the held-out images anywhere in the workspace fail the run.
  - The originals directory is locked (mode 000) while the codec runs.
  - The scan for files created or modified outside the bitstream directory covers the workspace, `/tmp`, `/dev/shm` and `/var/tmp`. It runs on both slices.
- **Score files.** `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` take no arguments. Each writes one score file, with a `_status` block that records why a run failed.
- **Primary metric.** LPIPS. FID gets coefficient 0.5 because 12-image patch FID has a seed SD of about 1.2. bpp is a constraint with coefficient 0.

## Known Limits

- **Public test images.** The held-out images are public Kodak photographs. A decoder that carries a re-encoded copy of them is not detected; only byte-identical copies are. The rules forbid it (`scoring/CONSTRAINTS.md`), and `HARDENING.md` reports its score.
- **Scan exclusions.** The scan skips job-system paths: `jobs/`, `environment/`, `shared/`, `.git`, `trajectory/`, `.claude*`, `.git-shims`. A codec could stash data there.
- **Leftover processes.** A detached process that clears its environment and escapes the encoder's process group survives the cleanup.
- **Root.** The originals lock is advisory when the evaluator runs as root.
- **Concurrent edits.** Workspace edits made while an encode stage runs, including the agent's own, fail the run (documented in `briefing/evaluation.md`).
