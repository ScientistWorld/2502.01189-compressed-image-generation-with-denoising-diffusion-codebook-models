# Paper's Method

## Key Contribution

**Denoising Diffusion Codebook Models (DDCM)**: A novel generative framework that replaces continuous Gaussian noise sampling in DDPMs with a **discrete, finite codebook** of pre-sampled Gaussian vectors. This produces images **jointly with their compressed bitstream representations**, enabling compression without additional training.

## Approach

### Core Idea
Standard DDPM sampling uses continuous noise `z ~ N(0,I)` at each reverse diffusion step. DDCM replaces this with a **codebook C_i** of K fixed iid Gaussian vectors per timestep i:

```
C_i = [z_i^(1), z_i^(2), ..., z_i^(K)],  each z_i^(k) ~ N(0,I)
```

Instead of sampling noise continuously, the process **selects an index k** from the codebook. The sequence of selected indices forms the compressed bitstream.

### Three Operating Modes

1. **Random Generation**: Sample indices uniformly at random → equivalent to DDPM with K=∞ in terms of quality (DDCM with K=64 matches DDPM FID).

2. **Image Compression**: For a target image x_0, select the index that maximizes alignment with the residual error:
   ```
   k_i = argmax_k <C_i(k), x_0 - x_hat_0|i>
   ```
   The indices are the compressed representation.

3. **Compressed Conditional Generation**: For restoration/editing tasks, select indices that guide the output toward a condition y using various loss functions.

### Matching Pursuit Refinement
To achieve higher bitrates, refine each noise vector as a convex combination of multiple codebook entries using matching pursuit.

### Key Properties
- Works with **any pre-trained DDM** without fine-tuning
- The codebooks are **fixed once and reused** — generated once, never updated
- Lossless compression: given indices, perfect reconstruction is guaranteed
- Mathematical connection to score-based posterior sampling

## Main Claims

1. **Generative Quality**: DDCM with K=64 achieves FID comparable to DDPM (K=∞) on ImageNet 256×256 and SD 2.1 768×768, showing the continuous space is redundant.

2. **Image Compression**: State-of-the-art perceptual compression on Kodak24, DIV2K, CLIC2020 at low bitrates — dominates existing methods on the rate-perception-distortion tradeoff.

3. **Compressed Conditional Generation**: Can solve image restoration tasks (colorization, super-resolution, face restoration) while producing compressed outputs, without using the condition for decompression.

4. **No Fine-tuning Required**: Works with any pretrained DDPM by modifying only the sampling process.

## Key Experiments
- ImageNet 256×256: class-conditional pixel-space DDM, K=64 matches DDPM FID
- Kodak24 512×512: SD 2.1, DDCM achieves best FID at ~0.03-0.15 BPP
- Restoration: compressed colorization, super-resolution, blind face restoration

## Implementation in This Workspace

- `method/codec.py` (called by `method/codec.sh`) is the gym's codec at the Kodak 0.030 bpp operating point.
  - It uses SD 2.1-base in latent space with T=1000 DDPM steps (η=1).
  - Each step has a seeded Gaussian codebook of K=256 entries. The final step uses a fixed single entry.
  - At each step it selects the index that maximizes ⟨C_i(k), x₀ − x̂₀|i⟩ (Eq. 7).
  - The bitstream is 999 indices × 8 bits = 999 bytes per image.
  - The decoder replays the same seeded codebooks from the indices alone.
- `method/ddcm_work/` holds the sampler and model-loading code (adapted from the official DDCM implementation).
- K is derived from the byte budget passed by the evaluator: `bits = min(8·budget // 999, 13)`. The paper's higher-rate points (matching pursuit with M > 1) are not scored here.
