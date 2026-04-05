# Evaluation

How success is measured for image compression and compressed image generation.

## Metrics

### Perceptual Quality
- **FID (Fréchet Inception Distance)**: Lower is better. Measures the distance between distributions of real and generated images in Inception-v3 feature space. Standard metric for evaluating generative model quality.
- **NIQE (Natural Image Quality Evaluator)**: Lower is better. No-reference perceptual quality metric.

### Distortion
- **PSNR (Peak Signal-to-Noise Ratio)**: Higher is better. Measures pixel-level fidelity to the original image.
- **LPIPS (Learned Perceptual Image Patch Similarity)**: Lower is better. Perceptual similarity using deep feature distances.

### Compression Efficiency
- **BPP (Bits Per Pixel)**: Lower is better for compression. The number of bits required to represent each pixel of the compressed image.
  - Computed as: `(T - 1) * log2(K) / (H * W)` for the standard scheme
  - Where T = number of diffusion timesteps, K = codebook size, H,W = image dimensions

### Rate-Perception-Distortion Tradeoff
- The key tradeoff in perceptual compression: at a given bitrate (BPP), better perceptual quality (lower FID) and lower distortion (higher PSNR, lower LPIPS) are both desirable.
- Methods should dominate competitors on this tradeoff — achieving both better perception and better distortion at the same bitrate.

## Baselines and Targets

**Target (from published results)**:
- At ~0.03 BPP on Kodak24: FID ~29, PSNR ~22.5, LPIPS ~0.19
- At ~0.05 BPP on Kodak24: FID ~25.6, PSNR ~23, LPIPS ~0.16
- At ~0.1 BPP on Kodak24: FID ~24.2, PSNR ~23.6, LPIPS ~0.14

**Reference baselines** (should be competitive):
- BPG: Traditional codec, struggles on perceptual quality
- HiFiC: GAN-based compression, strong perceptual quality but larger models
- PSC (Posterior Sampling Codec): DDM-based, shares pretrained model approach
- PerCo (SD): Fine-tuned Stable Diffusion for compression
- ILLM: Diffusion-based with implicit likelihood models

## Evaluation Protocol

### Core Compression Experiment
1. **Dataset**: Kodak24 (24 images, 512×512) as the primary benchmark. Additional evaluation on DIV2K (512×512 crops) and CLIC2020.
2. **Reference**: Use the entire dataset as reference for FID computation.
3. **Evaluation**: For each test image:
   - Compress the image to a bitstream at a target BPP
   - Decompress to produce the reconstructed image
   - Measure: BPP (actual), FID (against original), PSNR, LPIPS
4. **BPP control**: Vary BPP by adjusting K (codebook size) and T (timesteps used)
5. **FID computation**: Use the full dataset as reference distribution for patch-based FID

### Comparison
- Compare against published baselines at similar BPP levels
- The key comparison is the rate-perception-distortion curve: at each BPP level, which method achieves better perceptual quality (FID) and distortion (PSNR/LPIPS)?

### Notes
- For patch-based FID (used for Kodak, DIV2K patches), extract patches from each image and compare against reference patches from the same dataset
- Results should be reported as tables or curves showing BPP vs FID, BPP vs PSNR, BPP vs LPIPS
