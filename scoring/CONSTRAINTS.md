# Scientist Constraints

These constraints define what must stay fixed so future improvements reflect better compression methodology rather than easier data, extra side information, or resource scaling.

## Data

Use the provided Kodak24 benchmark as the active scored dataset. Keep the image identities, resolution, and preprocessing fixed when reporting `kodak24_compression`.

Acceptable:
- Scoring the provided Kodak24 images.
- Adding clearly labeled extra benchmarks in separate score entries.
- Using train/test splits supplied under `eval/` for validation checks.

Not acceptable:
- Replacing Kodak24 with an easier dataset while keeping the same experiment name.
- Dropping difficult images without reporting the subset.
- Evaluating on images used to tune hidden image-specific parameters unless that tuning cost is counted in the compressed representation.

## Compression Accounting

BPP must include all image-specific information needed to reconstruct the output. A fixed public decoder, fixed public model, or fixed public prior may be reused without counting its full storage cost, but any per-image side information passed to it must be counted.

The decoder must not access the uncompressed original image, hidden cached reconstructions, private services, or files outside the declared compressed representation and fixed public resources.

## Evaluation Protocol

Metrics must be computed by the provided evaluation scripts:

- FID: patch-based distributional comparison for Kodak24.
- PSNR: mean over paired original and reconstructed images.
- LPIPS: mean over paired original and reconstructed images.
- BPP: reported compressed size normalized by image pixels.

Do not change metric definitions, image resizing, patch extraction, or split membership while keeping the same experiment names.

## Resource Fairness

Any external dataset, model, or weight file used by a method must be public, reproducibly downloadable, and documented in `scripts/download.sh` or an equivalent method-specific download script. Paid APIs and private resources are out of scope.

Improvements should come from better low-bitrate representation and decoding choices, not from changing the benchmark, hiding information, or using unaccounted image-specific data.
