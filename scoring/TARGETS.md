# Evaluation Targets

This gym currently scores the low-bitrate image-compression claim represented by `kodak24_compression`. Every target below is represented in `scoring/reference.json` and in the reproduced `scoring/scores.json` entry.

## Primary: Perceptual Fidelity at Low Bitrate

**Goal:** minimize LPIPS for decompressed natural images while staying at the target bitrate.

- **Scored experiment:** `kodak24_compression`
- **Metric:** LPIPS, lower is better
- **Why it matters:** low LPIPS indicates that reconstructions remain perceptually close to the source images rather than merely plausible at the low-rate operating point.

## Benefit: Reconstruction Fidelity

**Goal:** keep decompressed images faithful to their originals while optimizing perceptual quality.

- **Scored experiment:** `kodak24_compression`
- **Metrics:** PSNR higher is better; FID lower is better
- **Why it matters:** these metrics prevent trivial improvements that produce realistic but unrelated images.

## Constraint: Compression Efficiency

**Goal:** maintain the reported low bit budget while improving image quality.

- **Scored experiment:** `kodak24_compression`
- **Metric:** BPP, lower is better
- **Requirement:** BPP must include all image-specific information required by the decoder.

## Scoring Rubric

For the active gym, `kodak24_compression` is the only experiment in `scoring/scores.json`, so its reference weight is renormalized to 100% at comparison time. The metric coefficients are intentionally asymmetric:

- **FID coefficient 1.0:** distribution-level perceptual-quality target. It remains scored, but is not the primary metric because the 12-image split makes FID high-variance.
- **PSNR coefficient 0.5:** fidelity benefit, weighted enough to penalize realistic but unrelated reconstructions.
- **LPIPS coefficient 0.5:** primary perceptual fidelity benefit, complementary to PSNR and stable enough for train/test split comparison.
- **BPP coefficient -0.3:** compression constraint. It discourages bitrate inflation without letting tiny bitrate changes dominate the quality metrics.

## Expansion Targets

`scoring/reference.json` also records additional paper-reported benchmarks for broader context. They are valid future expansion targets, but they are not active scoring targets until a compute run produces corresponding entries in `scoring/scores.json`.
