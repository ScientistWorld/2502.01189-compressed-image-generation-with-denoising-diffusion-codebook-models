# Evaluation

This environment evaluates low-bitrate image compression on natural images. The protocol is method-agnostic: any approach can be scored if it writes reconstructed images and reports a comparable compressed size.

## Primary Benchmark

The active reproduced benchmark is Kodak24 at 512x512 resolution. The evaluation uses the original images as references and reconstructed images produced by the candidate method.

The expected reconstruction naming convention is:

```text
<image_id>_decomp.png
```

For example, `kodim01_decomp.png` is the reconstruction for `kodim01.png`.

## Metrics

### Compression Efficiency

- **BPP (bits per pixel)**: lower is better. This must include all per-image information required to decode the reconstruction. If a method uses a fixed public decoder or model, those fixed resources do not count toward per-image BPP, but any image-specific metadata does.

### Perceptual Quality

- **FID (Frechet Inception Distance)**: lower is better. For Kodak24 this gym uses patch-based FID so the small 24-image benchmark still yields a usable distributional comparison.

### Reconstruction Fidelity

- **PSNR (Peak Signal-to-Noise Ratio)**: higher is better. Measures pixel-level fidelity to the source image.
- **LPIPS (Learned Perceptual Image Patch Similarity)**: lower is better. Measures perceptual similarity between each source image and reconstruction.

## Active Evaluation Flow

1. Ensure the benchmark images are available under `data/downloads/`.
2. Run a candidate method to produce reconstructed PNG files.
3. Run `scripts/evaluate.sh`, which calls only code under `eval/`.
4. Read `scoring/scores.json` for the reproduced metrics.

The evaluation script can also score precomputed reconstructions by passing explicit original and reconstructed directories. This keeps the scorer reusable for future methods that do not share the paper implementation.

## Scoring Interpretation

The active scored experiment is `kodak24_compression`. The primary metric is LPIPS because it is stable on the small train/test slices and directly measures perceptual fidelity to the source image. FID remains an important distribution-level perceptual-quality metric, PSNR acts as a pixel-fidelity check, and BPP is the compression constraint. A genuine improvement should improve perceptual quality or fidelity without hiding extra information in the compressed representation or increasing the bitrate outside the target operating point.

Reference-only entries in `scoring/reference.json` document additional paper results for context. They are not part of the active gym score until a future run adds corresponding reproduced results to `scoring/scores.json`.
