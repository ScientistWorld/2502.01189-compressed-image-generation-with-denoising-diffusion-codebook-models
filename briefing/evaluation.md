# Evaluation

The protocol is method-agnostic. Any codec that implements the interface below can be scored.

## Interface

Put an executable entry point at `method/codec.sh`:

```text
bash method/codec.sh encode <input_dir> <bitstream_dir> <budget_bytes>
bash method/codec.sh decode <bitstream_dir> <output_dir> <budget_bytes>
```

- **encode**: read every `<name>.png` (512×512 RGB) in `<input_dir>` and write `<name>.bin` to `<bitstream_dir>`. Write nothing anywhere else. Scratch space is the private `$TMPDIR`/`$HOME` that the evaluator provides; it is deleted after the stage.
- **decode**: read every `<name>.bin` and write `<name>.png` (512×512 RGB) to `<output_dir>`. The bitstreams are copied fresh under **new random names**, so the decoder can identify an image only by its bytes.
- Each stage runs as a fresh process with the workspace as its working directory. Environment caches point to scratch space, and Hugging Face / Transformers are in offline mode. Load any pretrained weights from the workspace (`data/downloads/...`) by path.

## Data Splits

- **Train slice** (`scripts/evaluate_train.sh`, also `scripts/evaluate.sh`): 12 Kodak images in `data/downloads/kodak24`. Use it to develop and tune.
- **Test slice** (`scripts/evaluate_test.sh`): the other 12 Kodak images. They are held by the test evaluator only. Never read them from a codec.

Both scripts take **no arguments**. They score whatever `method/codec.sh` is on disk and write `scoring/scores_train.json` or `scoring/scores_test.json`.

## Metrics (experiment `kodak24_compression`)

All numbers are recomputed by the evaluator from the bitstream sizes and the decoded pixels. Nothing a codec reports about itself is read.

| Metric | Direction | Definition |
|---|---|---|
| `bpp` | lower | total bitstream bytes × 8 / (12 × 512 × 512) |
| `lpips` (primary) | lower | mean LPIPS (AlexNet, v0.1) between each original and its reconstruction |
| `fid` | lower | FID between 64×64 patches of the originals and of the reconstructions. The patches are a non-overlapping grid plus the grid shifted by 32 px. |
| `psnr` | higher | mean per-image PSNR on 8-bit RGB (capped at 60 dB per image) |

With 12 images, patch FID sits on a different absolute scale than the paper's 24-image FID. Compare methods within this gym rather than against the paper's FID number.

## Reference Points in Every Scores File

- `Ours_0.030bpp`: the submitted codec.
- `WebP_0.030bpp`: a fixed classical baseline. It is computed inside the evaluator at the same per-image byte budget (best downscale/quality pair that fits), and does not depend on the submission.

## Failure Rules

The evaluator first writes the worst value of every metric (`bpp` = budget, `psnr` = 0, `lpips` = 1, `fid` = 500). It replaces these only after a complete, valid run, so a crash or a kill leaves a failed score, never a missing one. A run also fails, with worst values, if:

- the codec exits non-zero, or misses or mis-sizes an output;
- the mean bitstream size exceeds the budget;
- the encoder creates or modifies any file outside its bitstream directory, in the workspace or in shared temp locations;
- the pinned original images or the metric network weights do not match their SHA-256 hashes;
- any metric is non-finite, or the fidelity is physically implausible for this rate (mean PSNR > 35 dB or LPIPS < 0.02; the best known codecs at this rate are near 22–24 dB and LPIPS ≈ 0.2).

There is no wall-clock limit inside the evaluator. A run has to finish within the job time limit.

**Do not edit workspace files while an evaluation is encoding.** The side-channel check cannot tell your own edits from the codec's, so a file you change in the workspace during the encode stage fails the run. Job logs under `jobs/` and `.git` are exempt.

## Scoring Interpretation

The coefficients in `scoring/reference.json` are:

- LPIPS 1.0 (primary)
- FID 0.5
- PSNR 0.5
- bpp 0

bpp is a hard constraint: over budget fails the run. It is not a reward, so using fewer bytes than the budget earns nothing. A genuine improvement lowers LPIPS/FID or raises PSNR within the budget, on the held-out images, through the bitstream alone.

On the 12 test images, seed-to-seed noise of a stochastic codec is about:

- LPIPS SD 0.0015
- FID SD 1.2
- PSNR SD 0.055 dB

See `scoring/TARGETS.md` for the reference values and the margins that count as a real difference.
