# Experiment Overview

## kodak24_compression
Tests the core image compression capability on a standard benchmark of 24 natural images. Evaluates perceptual quality (FID), distortion (PSNR, LPIPS), and compression efficiency (BPP) across different bitrate levels. This is the primary evaluation of the method.

## clic2020_compression
Tests image compression on the CLIC2020 professional photography dataset. Evaluates the same metrics at similar bitrates as Kodak24, providing a second benchmark for compression quality.

## div2k_compression
Tests image compression on the DIV2K high-quality image dataset (validation set). Evaluates the method across a different dataset with higher resolution images.

## imagenet_compression
Tests image compression using a pixel-space generative model (instead of a latent-space model) on ImageNet validation images. Evaluates the method's generality across different model architectures.

## ddpm_vs_ddcm_generation
Tests whether restricting the generative process to a small discrete set of noise choices (instead of continuous Gaussian) maintains sample quality. Uses FID to compare against the continuous baseline.
