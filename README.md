# Compressed Image Generation with Denoising Diffusion Codebook Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.01189"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.01189-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.01189](https://arxiv.org/abs/2502.01189) |
|:---|:---|
| **Domain** | Computer Vision / Image Compression & Generative Models |
| **TL;DR** | DDCM replaces continuous Gaussian noise sampling in diffusion models with discrete codebook selection, enabling joint image generation and compression without model fine-tuning. |

## Summary

This paper introduces Denoising Diffusion Codebook Models (DDCM), which modify the reverse sampling process of pre-trained Denoising Diffusion Probabilistic Models (DDPMs) by replacing random Gaussian noise draws with selections from pre-defined, fixed codebooks of Gaussian vectors. Since the sampling process is now governed entirely by discrete index choices, every generated image is accompanied by a compact bitstream representation of those indices — effectively a losslessly compressed form of the output. The method preserves the high perceptual quality of standard DDPMs even with very small codebooks (K=64). The paper applies DDCM to image compression, achieving state-of-the-art rate-perception-distortion tradeoffs on Kodak24, DIV2K, and CLIC2020, and extends the framework to compressed conditional generation tasks including image restoration.

## Problem

How can natural images be represented at extremely low bitrates while preserving both perceptual realism and recognizable fidelity to the original image?

This gym treats the task as image compression. A method receives RGB input images and must produce:

1. A compact representation containing all information needed for decoding.
2. A reconstructed RGB image decoded from that representation.

The method may use learned models, generative priors, classical codecs, or other compression strategies. Success is measured only by the shared evaluation protocol, not by any particular implementation style.

## The paper's method

**Denoising Diffusion Codebook Models (DDCM)**: A novel generative framework that replaces continuous Gaussian noise sampling in DDPMs with a **discrete, finite codebook** of pre-sampled Gaussian vectors. This produces images **jointly with their compressed bitstream representations**, enabling compression without additional training.

## Key results of the paper

- DDCM with K=64 matches DDPM (K=∞) FID on ImageNet 256×256, proving the continuous Gaussian space is redundant
- On Kodak24 at ~0.05 BPP: FID 25.6, PSNR 23.0, LPIPS 0.16 — dominates BPG, PSC, PerCo at similar bitrates
- On CLIC2020 at ~0.05 BPP: FID 7.8, PSNR 23.7, LPIPS 0.14 — significantly better than all baselines at low bitrates
- Compressed restoration produces high-quality outputs with automatic bitstream generation (no condition needed for decompression)

## Run it

```bash
pip install sciworld
sw research 2502.01189 --mode innovate --agent claude-code
sw evaluate 2502.01189
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

