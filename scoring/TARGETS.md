# Evaluation Targets

This document describes what a scientist could optimize and how to measure it for DDCM compressed image generation.

## Primary: perceptual_quality
**Achieve high perceptual quality at low bitrates on standard compression benchmarks.**
- **Metric**: FID (Fréchet Inception Distance) — lower is better
- **Evaluation**: Compute FID between decompressed images and original images on Kodak24/DIV2K/CLIC2020
- **Note**: Lower FID = better perceptual quality matching the original image distribution

## Primary: compression_efficiency
**Achieve low bits-per-pixel (BPP) while maintaining quality.**
- **Metric**: BPP — lower is better (for a given quality level)
- **Evaluation**: BPP = total_bits / (H × W), computed from bitstream size or from K,T parameters
- **Note**: BPP should be computed from the actual compressed bitstream file, or theoretically as (T-1) × log₂(K) / (H × W) for M=1

## Constraint: distortion_control
**Maintain reasonable distortion levels (PSNR/LPIPS) at target bitrates.**
- **Metric**: PSNR — higher is better; LPIPS — lower is better
- **Evaluation**: Compute PSNR and LPIPS between original and decompressed images
- **Note**: Very low PSNR or very high LPIPS indicates unacceptable distortion

## Ablation: codebook_size_impact
**Smaller codebooks should still produce reasonable quality (proving redundancy of continuous space).**
- **Metric**: FID at different K values (K=64, K=256, K=1024, K=4096, K=8192)
- **Evaluation**: Run compression at each K value and measure FID
- **Note**: DDCM with K=64 should be competitive with DDPM (K=∞), demonstrating the method works

## Secondary: reconstruction_exactness
**Compressed bitstream should allow exact reconstruction of the generated image.**
- **Metric**: BPP vs FID curve — lower BPP at a given FID is better
- **Evaluation**: Plot rate-distortion and rate-perception curves
- **Note**: This is about demonstrating the tradeoff between bitrate and quality
