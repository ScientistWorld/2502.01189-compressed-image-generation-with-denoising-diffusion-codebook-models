# Problem Definition

## Research Question

How can we produce high-quality image samples from a generative diffusion model along with their **losslessly compressed bitstream representations**, without requiring additional training or fine-tuning of the diffusion model itself?

Specifically, standard Denoising Diffusion Probabilistic Models (DDPMs) use continuous Gaussian noise during their reverse sampling process, which yields an unbounded representation space — every generated image has a unique noise vector that cannot be efficiently compressed or stored. The research question is: can we restrict the sampling process to choose noise from a **finite, discrete codebook** while maintaining generation quality? And if so, can this discrete sampling enable **compressed image generation** where every output image comes with a compact bitstream?

## Why It Matters

- **Image compression**: Producing compressed representations alongside generated images enables efficient storage and transmission, especially for generative-model-based codecs.
- **Compressed conditional generation**: Many downstream tasks (restoration, editing, synthesis) require both high-quality outputs and compact representations — a unified framework would be valuable.
- **Representational efficiency**: Understanding whether the continuous Gaussian space is redundant could lead to more efficient generative models.

## Success Criteria

A successful solution should:

1. **Maintain sample quality**: The compressed sampling process should produce images whose perceptual quality (measured by FID) is comparable to standard DDPM sampling on the same pre-trained model.
2. **Produce compact bitstreams**: The compressed representation should have a bits-per-pixel (BPP) rate competitive with or better than existing perceptual compression methods.
3. **Support reconstruction**: The compressed bitstream should allow lossless reconstruction of the generated image (or near-lossless for lossy compression settings).
4. **Work with pre-trained models**: The approach should be applicable to any pre-trained DDPM without requiring fine-tuning.
5. **Scale to real images**: Beyond generation, the method should compress real input images effectively, achieving good rate-perception-distortion tradeoffs.
