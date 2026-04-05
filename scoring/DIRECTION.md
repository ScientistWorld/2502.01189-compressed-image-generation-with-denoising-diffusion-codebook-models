# Research Direction

## Research Problem

This paper addresses the problem of **compressed image generation** — producing high-quality image samples from diffusion models jointly with their compressed bitstream representations. The core question is whether the continuous Gaussian noise space in DDPMs is redundant, and whether restricting sampling to a discrete codebook can enable efficient compression without sacrificing perceptual quality.

## Core Contribution

The paper's novelty is **Denoising Diffusion Codebook Models (DDCM)** — replacing continuous Gaussian noise sampling with **discrete codebook selection** at each reverse diffusion step. This makes every generated image simultaneously a compressed representation (the sequence of codebook indices). The scientist should focus on improving this discrete sampling / compression framework.

Specifically, the contribution areas are:
1. **Index selection strategies**: How to choose the optimal codebook entry at each step (currently: inner product with residual)
2. **Codebook construction**: How the Gaussian vectors are organized (currently: random iid samples)
3. **Bitrate control**: How to achieve higher bitrates efficiently (currently: matching pursuit refinement)
4. **Entropy coding**: Whether the indices can be compressed further using entropy coding
5. **Generalization**: How the approach applies to different downstream tasks (restoration, editing, synthesis)

## Approach Scope

The scientist should focus on improving the **index selection algorithm** or **bitstream encoding** within the DDCM framework. Acceptable approaches include:

- **Improved noise selection**: Different loss functions for choosing the best codebook entry (e.g., perceptual loss guidance, diffusion-based guidance)
- **Better bitstream encoding**: Entropy coding of indices, arithmetic coding, context modeling
- **Adaptive codebook usage**: Different K values for different timesteps
- **Matching pursuit improvements**: Better coefficient quantization, different atom construction
- **Multi-scale codebooks**: Hierarchical or adaptive codebook structures
- **Post-processing**: Refinement of the decompressed output without changing the base DDM

## Out of Bounds

- **Replacing the DDM**: Using a different generative model (GAN, VAE, autoregressive model) as the base — the paper's thesis is specifically about DDMs
- **Fine-tuning the DDM**: Training or fine-tuning the diffusion model weights — the contribution is modifying sampling, not training
- **Training new models**: Training any neural network component from scratch — the method uses pretrained models without modification
- **Changing the evaluation**: Using different datasets, metrics, or evaluation protocols than the paper's standard benchmarks

## Mathematical Framework

The scientist should work within the mathematical framework of DDCM:
- The generative process: x_{i-1} = μ_i(x_i) + σ_i C_i(k_i) where C_i is the codebook and k_i is the selected index
- The compression objective: maximizing inner product <C_i(k), x_0 - x̂_0|i> for best match
- The rate-perception-distortion tradeoff: understanding how BPP, FID, and PSNR interact

The scientist should NOT introduce fundamentally different mathematical frameworks (e.g., switching to score-based models with different SDEs, or completely different compression paradigms).
