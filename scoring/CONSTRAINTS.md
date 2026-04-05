# Scientist Constraints

A scientist agent will attempt to improve on the reproduced DDCM results. These constraints define what must be held fixed.

## Model
The scientist must use **Stable Diffusion 2.1** (stabilityai/stable-diffusion-2-1) or **Stable Diffusion 2.1-base** (stabilityai/stable-diffusion-2-1-base) as the pretrained diffusion model. The paper's contribution is a novel sampling/compression scheme — not a new model architecture. Switching to a different diffusion model (e.g., SDXL, DALL-E, etc.) would change the evaluation and not demonstrate methodological improvement.

**Reasoning**: The paper demonstrates DDCM works with ANY pretrained DDM by modifying only the sampling process. A scientist who swaps in a larger or different model may improve results through scaling, not methodology. The evaluation must isolate the methodological contribution.

**Acceptable**: Fine-tuning hyperparameters (K, T, M, C), modifying the index selection algorithm, adding entropy coding, improving the matching pursuit refinement, etc.
**Not acceptable**: Using a different pretrained DDM as the base model (e.g., SDXL, Imagen, etc.)

## Data
The scientist must evaluate on the **Kodak24 dataset** (512×512, 24 images) as the primary benchmark. Results should also be reported on **DIV2K validation set** (high-resolution crops) and **CLIC2020** if available.

**Reasoning**: These are the standard benchmarks used in the paper. Evaluating on different datasets makes comparison meaningless.

**Acceptable**: Using the provided Kodak24, DIV2K, CLIC2020 datasets; computing metrics on any subset; comparing different methods on the same data.
**Not acceptable**: Using entirely different datasets (CIFAR-10, ImageNet val, etc.) for the compression task without justification.

## Evaluation Protocol
Metrics must be computed as follows:
- **FID**: Use patch-based FID for Kodak (64×64 patches), using the full dataset as reference
- **PSNR**: Compute per-image and report mean
- **LPIPS**: Compute per-image and report mean using LPIPS-alex network
- **BPP**: Compute from actual bitstream file size, or from K,T parameters using BPP = (T-1) × log₂(K) / (H × W) for M=1

## Method Scope
The scientist's improvement must come from modifying the **index selection strategy** or **codebook construction** — not from:
- Changing the base DDM
- Adding additional neural networks for post-processing
- Using test-time optimization of the denoiser
- Changing the DDPM/DDIM scheduler parameters

## Compliance Checklist
- [ ] Using Stable Diffusion 2.1 (or 2.1-base) as the base DDM
- [ ] Evaluating on Kodak24 as primary benchmark
- [ ] Using patch-based FID for Kodak (64×64 patches)
- [ ] Computing BPP from K,T parameters or actual bitstream size
- [ ] Not modifying the pretrained DDM weights
