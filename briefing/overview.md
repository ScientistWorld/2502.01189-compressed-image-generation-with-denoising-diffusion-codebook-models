# Overview

- **Paper ID:** 2502.01189
- **Title:** Compressed Image Generation with Denoising Diffusion Codebook Models
- **Domain:** Computer Vision / Image Compression & Generative Models
- **TL;DR:** DDCM replaces continuous Gaussian noise sampling in diffusion models with discrete codebook selection, enabling joint image generation and compression without model fine-tuning.

## Short Summary

This paper introduces Denoising Diffusion Codebook Models (DDCM), which modify the reverse sampling process of pre-trained Denoising Diffusion Probabilistic Models (DDPMs) by replacing random Gaussian noise draws with selections from pre-defined, fixed codebooks of Gaussian vectors. Since the sampling process is now governed entirely by discrete index choices, every generated image is accompanied by a compact bitstream representation of those indices — effectively a losslessly compressed form of the output. The method preserves the high perceptual quality of standard DDPMs even with very small codebooks (K=64). The paper applies DDCM to image compression, achieving state-of-the-art rate-perception-distortion tradeoffs on Kodak24, DIV2K, and CLIC2020, and extends the framework to compressed conditional generation tasks including image restoration.

## Key Results

- DDCM with K=64 matches DDPM (K=∞) FID on ImageNet 256×256, proving the continuous Gaussian space is redundant
- On Kodak24 at ~0.05 BPP: FID 25.6, PSNR 23.0, LPIPS 0.16 — dominates BPG, PSC, PerCo at similar bitrates
- On CLIC2020 at ~0.05 BPP: FID 7.8, PSNR 23.7, LPIPS 0.14 — significantly better than all baselines at low bitrates
- Compressed restoration produces high-quality outputs with automatic bitstream generation (no condition needed for decompression)
