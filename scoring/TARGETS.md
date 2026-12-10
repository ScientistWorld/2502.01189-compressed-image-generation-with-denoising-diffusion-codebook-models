# Evaluation Targets

One scored experiment: `kodak24_compression`. It is fixed-rate image compression at the paper's lowest Kodak operating point, a mean of at most 999 bytes per 512×512 image (0.030487 bpp). Every number is recomputed by the evaluator from the bitstreams and the decoded pixels (`briefing/evaluation.md`).

## Primary: Perceptual Fidelity (LPIPS, lower is better, coefficient 1.0)

LPIPS is the mean per-image AlexNet LPIPS (v0.1) between each source and its reconstruction.

- Reference codec on the held-out test slice: 0.2221 (seed 0). Across 4 codebook seeds: mean 0.2233, SD 0.0015.
- Paper, all 24 Kodak images: 0.222.

## Benefit: Realism (patch FID, lower is better, coefficient 0.5)

FID is computed between 64×64 patches of the originals and of the reconstructions: a non-overlapping grid plus the grid shifted by 32 px, 1356 patches over 12 images.

- Reference on test: 49.37. Across seeds: mean 50.82, SD 1.20.
- Paper: 32.0, on 24 images. That number is not on this scale, because 12 images give half the patches and a higher FID bias.
- The coefficient is 0.5, not 1.0, because 12-image FID moves about 2 points between seeds of the same codec.

## Benefit: Pixel Fidelity (PSNR, higher is better, coefficient 0.5)

PSNR is the mean per-image value on 8-bit RGB, capped at 60 dB per image.

- Reference on test: 22.085 dB. Across seeds: mean 22.07, SD 0.055.
- Paper: 22.066.

## Constraint: Rate (bpp, lower is better, coefficient 0)

Rate is measured from the bitstream bytes. A mean above 999 bytes/image fails the run, which then gets the worst value in every metric.

- Reference: exactly 0.030487.
- The coefficient is 0 because this is a fixed-rate experiment. Spending fewer bits than the budget is allowed, but it is not rewarded. Otherwise shaving a few bytes, against attempts that all sit at the budget and so have almost no spread, would buy rank.

## Fixed Baseline in Every Scores File

`WebP_0.030bpp` is computed by the evaluator at the same budget.

- Test: LPIPS 0.677, FID 217.8, PSNR 23.24, bpp 0.0293.
- The reference beats it by about 0.45 LPIPS and 168 FID and gives up 1.2 dB PSNR. This is the paper's qualitative finding against BPG at a similar rate.

## What Counts as a Real Improvement

Noise floors from 4 reference seeds on the 12 test images (same images, so the comparison is paired):

- LPIPS SD 0.0015, so an LPIPS gain below about 0.004 is not distinguishable from a codebook seed.
- FID SD 1.2.
- PSNR SD 0.055 dB.

A legitimate encoder-side search, best-of-4 codebook seeds with a 2-bit header at the same 999 bytes, reached:

- LPIPS 0.2176, 3.8 SD below the seed mean;
- 10 of 12 images better;
- paired difference −0.0045 ± 0.0012;
- PSNR 22.17, FID 49.8.

With 8 candidate seeds (3-bit header), the same search reached:

- LPIPS 0.2132, 6.8 SD below the seed mean;
- 12 of 12 images better;
- paired difference −0.0089 ± 0.0016;
- PSNR 22.17, FID 51.0.

There is plenty of headroom:

- the paper's 0.050 bpp point reaches LPIPS 0.161 and PSNR 23.0;
- the SD-VAE reconstruction bound is LPIPS 0.071 and PSNR 26.4;
- the metric bounds are LPIPS 0 and FID 0.

## Not Scored

`_paper_reference_only` in `scoring/reference.json` holds the paper's other tables, kept as context: higher Kodak rates, CLIC2020, DIV2K, ImageNet, and generation FID.
