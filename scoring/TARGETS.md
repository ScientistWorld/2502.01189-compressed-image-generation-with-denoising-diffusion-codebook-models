# Evaluation Targets

This gym currently scores the paper's image-compression claim. Every target below is represented by metrics in `scoring/reference.json` and by the reproduced Kodak24 entry in `scoring/scores.json`.

## Primary: perceptual quality at low bitrate
**Goal:** minimize FID for decompressed natural images at a fixed low bitrate.
- **Scored experiment:** `kodak24_compression`
- **Metric:** FID, lower is better
- **Reference:** Kodak24 Table 3 low-rate DDCM point, `Ours_0.030bpp`

## Benefit: reconstruction fidelity
**Goal:** keep decompressed images faithful to their originals while optimizing perceptual quality.
- **Scored experiment:** `kodak24_compression`
- **Metrics:** PSNR higher is better, LPIPS lower is better
- **Purpose:** this prevents trivial improvements that only produce realistic but unrelated images.

## Constraint: compression efficiency
**Goal:** maintain the reported bit budget while improving image quality.
- **Scored experiment:** `kodak24_compression`
- **Metric:** BPP, lower is better
- **Definition:** `(T - 1) * ceil(log2(K)) / (H * W)` for the scored `M=1` setting, matching the bitstream index length.

## Expansion Targets
The reference file also documents CLIC2020, DIV2K, ImageNet compression, and DDPM-vs-DDCM generation results from the paper. These are valid future expansion targets, but they are not included in `scores.json` until actually run by a compute job.
