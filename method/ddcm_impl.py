"""
DDCM Core Implementation

This module implements Denoising Diffusion Codebook Models (DDCM) for
image compression using pre-trained Stable Diffusion models.

The key idea: replace random Gaussian noise z ~ N(0,I) in DDPM sampling
with selections from pre-defined codebooks C_i of fixed Gaussian vectors.
The sequence of selected indices forms the compressed bitstream.
"""

import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline
from typing import Optional, Tuple, Dict, List, Any


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)


class DDCMWrapper:
    """
    Wraps a Stable Diffusion pipeline to support DDCM operations.

    Supports:
    - Standard DDPM sampling (random codebook selection)
    - DDCM compression (greedy index selection)
    - DDCM decompression (using pre-selected indices)
    """

    def __init__(
        self,
        model_id: str,
        timesteps: int = 1000,
        device: torch.device = None,
        float16: bool = False,
        hf_token: Optional[str] = None,
    ):
        """
        Args:
            model_id: HuggingFace model ID (e.g., 'stabilityai/stable-diffusion-2-1')
            timesteps: Number of diffusion timesteps for sampling
            device: torch device
            float16: Use float16 precision
            hf_token: HuggingFace token for gated models
        """
        self.model_id = model_id
        self.num_timesteps = timesteps
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.float16 = float16

        dtype = torch.float16 if float16 else torch.float32

        # Load the pipeline
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            token=hf_token,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)

        # Use the same stochastic DDIM-style scheduler wrapper as the runnable
        # reproduction path under method/ddcm_work. With eta=1 the codebook
        # entry replaces the Gaussian variance noise in each reverse step.
        self.pipeline.scheduler = DDIMScheduler.from_pretrained(
            model_id,
            subfolder="scheduler",
            torch_dtype=dtype,
            token=hf_token,
            timestep_spacing="linspace",
        )

        self.pipeline.scheduler.set_timesteps(timesteps, device=self.device)

        # Adjust timestep[0] if it starts at 1000
        if len(self.pipeline.scheduler.timesteps) > 0:
            if self.pipeline.scheduler.timesteps[0] == 1000:
                self.pipeline.scheduler.timesteps = self.pipeline.scheduler.timesteps - 1

    @property
    def timesteps(self) -> torch.Tensor:
        return self.pipeline.scheduler.timesteps

    @property
    def dtype(self) -> torch.dtype:
        return self.pipeline.unet.dtype

    @property
    def vae_scaling_factor(self) -> float:
        return getattr(self.pipeline.vae.config, "scaling_factor", 0.18215)

    @property
    def latent_downsample_factor(self) -> int:
        return getattr(self.pipeline, "vae_scale_factor", 8)

    def get_image_size(self) -> int:
        """Get the native image size of the model."""
        return self.pipeline.unet.config.sample_size * self.latent_downsample_factor

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """Encode image to latent space."""
        return self.pipeline.vae.encode(x).latent_dist.mode() * self.vae_scaling_factor

    def decode_image(self, x: torch.Tensor) -> torch.Tensor:
        """Decode latent to image space."""
        x = x / self.vae_scaling_factor
        return self.pipeline.vae.decode(x).sample.clamp(-1, 1)

    def get_latent_shape(self, image_size: int) -> Tuple[int, ...]:
        """Get the shape of the latent tensor for a given image size."""
        latent_h = image_size // 8
        latent_w = image_size // 8
        in_channels = self.pipeline.unet.config.in_channels
        return (in_channels, latent_h, latent_w)

    def encode_prompt(
        self,
        prompt: str = "",
        negative_prompt: Optional[str] = None,
        do_cfg: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a text prompt to embeddings."""
        return self.pipeline.encode_prompt(
            prompt, self.device, 1, do_cfg, negative_prompt
        )

    def get_x0_hat(
        self,
        xt: torch.Tensor,
        epst: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute predicted x0 from noisy sample and predicted noise."""
        alpha_prod_t = self.pipeline.scheduler.alphas_cumprod[t]
        beta_prod_t = 1 - alpha_prod_t
        pred_type = self.pipeline.scheduler.config.prediction_type

        if pred_type == "epsilon":
            pred_x0 = (xt - beta_prod_t ** 0.5 * epst) / alpha_prod_t ** 0.5
        elif pred_type == "v_prediction":
            pred_x0 = (alpha_prod_t ** 0.5) * xt - (beta_prod_t ** 0.5) * epst
        else:
            pred_x0 = (xt - beta_prod_t ** 0.5 * epst) / alpha_prod_t ** 0.5

        return pred_x0

    def predict_noise(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        prompt_embeds: torch.Tensor,
        guidance_scale: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict noise with optional classifier-free guidance."""
        do_cfg = prompt_embeds.shape[0] > 1

        if do_cfg:
            xt_batch = torch.cat([xt] * 2)
        else:
            xt_batch = xt

        noise_pred = self.pipeline.unet(
            xt_batch, t, encoder_hidden_states=prompt_embeds, return_dict=False
        )[0]

        if do_cfg:
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)
            return noise_pred, noise_uncond, noise_text
        return noise_pred, noise_pred, None

    def ddcm_step(
        self,
        xt: torch.Tensor,
        x0_hat: torch.Tensor,
        epst: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        eta: float = 1.0,
    ) -> torch.Tensor:
        """
        Perform a DDCM reverse step.

        Args:
            xt: Current noisy sample
            x0_hat: Predicted clean image
            epst: Predicted noise
            t: Current timestep
            noise: Noise vector from codebook
            eta: DDIM stochasticity parameter
        """
        alpha_prod_t = self.pipeline.scheduler.alphas_cumprod[t]
        alpha_prod_t_prev = self.pipeline.scheduler.alphas_cumprod[t - 1] if t > 0 else self.pipeline.scheduler.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t

        # Compute variance
        prev_t = t - self.pipeline.scheduler.config.num_train_timesteps // self.pipeline.scheduler.num_inference_steps
        if prev_t < 0:
            prev_t = 0
        variance = self._get_variance(t, prev_t)
        std_dev_t = eta * variance ** 0.5

        # Direction
        pred_type = self.pipeline.scheduler.config.prediction_type
        if pred_type == "epsilon":
            model_direction = epst
        else:
            model_direction = (alpha_prod_t ** 0.5) * epst + (beta_prod_t ** 0.5) * xt

        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t ** 2) ** 0.5 * model_direction
        prev_sample = alpha_prod_t_prev ** 0.5 * x0_hat + pred_sample_direction

        if eta > 0:
            prev_sample = prev_sample + std_dev_t * noise

        return prev_sample

    def _get_variance(self, t: torch.Tensor, prev_t: torch.Tensor) -> torch.Tensor:
        alpha_prod_t = self.pipeline.scheduler.alphas_cumprod[t]
        alpha_prod_t_prev = self.pipeline.scheduler.alphas_cumprod[prev_t] if prev_t >= 0 else self.pipeline.scheduler.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        variance = (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
        return variance.clamp(min=1e-20)


def ddcm_compress(
    model: DDCMWrapper,
    image: torch.Tensor,
    K: int = 256,
    M: int = 1,
    C_bits: int = 3,
    t_range: Tuple[int, int] = (999, 1),
    guidance_scale: float = 0.0,
    seed: int = 88888888,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Compress an image using DDCM.

    Args:
        model: DDCMWrapper instance
        image: Input image tensor [1, 3, H, W] in [-1, 1]
        K: Codebook size (number of noise candidates per timestep)
        M: Number of matching pursuit refinement iterations
        C_bits: Bits per coefficient for matching pursuit
        t_range: Timestep range to optimize
        guidance_scale: Classifier-free guidance scale
        seed: Random seed

    Returns:
        reconstructed: Decompressed image [1, 3, H, W]
        bitstream_info: Dict containing indices, coefficients, and BPP
    """
    set_seed(seed)

    dtype = model.dtype
    device = model.device

    # Encode image to latent
    enc = model.encode_image(image.to(dtype))
    latent_shape = enc.shape[1:]
    latent_size = enc.shape[-1]

    image_size = image.shape[-1]

    # Number of timesteps to optimize
    timesteps_to_optimize = len([t for t in model.timesteps if t_range[0] >= t >= t_range[1]])
    bits_per_index = int(np.ceil(np.log2(K)))

    # Calculate BPP
    if M == 1:
        bpp = (timesteps_to_optimize - 1) * bits_per_index / (image_size ** 2)
    else:
        bpp = (timesteps_to_optimize - 1) * (M * bits_per_index + (M - 1) * C_bits) / (image_size ** 2)

    # Initialize latent
    set_seed(100000)
    xt = torch.randn(1, *latent_shape, device=device, dtype=dtype)

    noise_indices = []
    coeff_indices = []

    # Compression loop
    for idx, t in enumerate(model.timesteps):
        set_seed(idx)
        optimize_t = (t_range[0] >= t >= t_range[1])

        # Generate codebook (K noise samples)
        if optimize_t:
            codebook = torch.randn(K, *xt.shape[1:], device=device, dtype=dtype)
        else:
            codebook = torch.randn(1, *xt.shape[1:], device=device, dtype=dtype)

        # Predict x0
        prompt_embeds = torch.zeros(1, 77, model.pipeline.unet.config.cross_attention_dim or 768, device=device, dtype=dtype)
        noise_pred, _, _ = model.predict_noise(xt, t, prompt_embeds, guidance_scale)
        x0_hat = model.get_x0_hat(xt, noise_pred, t)

        if optimize_t and t >= 1:
            # Select codebook entry that maximizes alignment with residual
            residual = (enc - x0_hat).reshape(1, -1)
            codebook_flat = codebook.reshape(K, -1)

            dot_prods = torch.matmul(codebook_flat, residual.T).squeeze()

            if M == 1:
                best_idx = torch.argmax(dot_prods)
                best_noise = codebook[best_idx]
                t_indices = [best_idx.item()]
                t_coeffs = []
            else:
                # Matching pursuit
                best_noise = codebook[torch.argmax(dot_prods)]
                best_dot = dot_prods[torch.argmax(dot_prods)]
                t_indices = [torch.argmax(dot_prods).item()]
                t_coeffs = []

                pursuit_coefs = torch.linspace(0, 1, 2 ** C_bits)[1:]
                for m in range(M - 1):
                    codebook_flat_p = codebook.reshape(K, -1)
                    current_noise_flat = best_noise.reshape(1, -1)

                    dot_prods_m = torch.matmul(codebook_flat_p, (enc - x0_hat).reshape(1, -1).T).squeeze()
                    residuals = []
                    for k in range(K):
                        best_dot_k = dot_prods_m[k]
                        residuals.append(best_dot_k)

                    residuals = torch.stack(residuals)
                    best_m_idx = torch.argmax(residuals)
                    best_dot_m = residuals[best_m_idx]
                    if best_dot_m <= best_dot:
                        break
                    best_noise = codebook[best_m_idx]
                    best_dot = best_dot_m
                    t_indices.append(best_m_idx.item())

            noise_indices.append(t_indices)
            coeff_indices.append(t_coeffs)
        else:
            best_noise = codebook[0]
            if t >= 1:
                noise_indices.append([0])
                coeff_indices.append([])

        # DDCM reverse step
        xt = model.ddcm_step(xt, x0_hat, noise_pred, t, best_noise.unsqueeze(0), eta=1.0)

    # Decode
    reconstructed = model.decode_image(xt)

    bitstream_info = {
        "noise_indices": noise_indices,
        "coeff_indices": coeff_indices,
        "bpp": bpp,
        "K": K,
        "M": M,
        "C_bits": C_bits,
        "t_range": t_range,
        "model_id": model.model_id,
    }

    return reconstructed, bitstream_info


def ddcm_decompress(
    model: DDCMWrapper,
    bitstream_info: Dict[str, Any],
    image_size: int = 512,
    guidance_scale: float = 0.0,
    seed: int = 100000,
) -> torch.Tensor:
    """
    Decompress an image from its DDCM bitstream.

    Args:
        model: DDCMWrapper instance
        bitstream_info: Dict containing noise_indices, coeff_indices, etc.
        image_size: Size of the image to reconstruct
        guidance_scale: Classifier-free guidance scale
        seed: Random seed for decompression

    Returns:
        reconstructed: Decompressed image [1, 3, H, W]
    """
    dtype = model.dtype
    device = model.device

    K = bitstream_info["K"]
    M = bitstream_info["M"]
    C_bits = bitstream_info["C_bits"]
    t_range = bitstream_info["t_range"]
    noise_indices = bitstream_info["noise_indices"]
    coeff_indices = bitstream_info["coeff_indices"]

    latent_shape = model.get_latent_shape(image_size)
    set_seed(seed)
    xt = torch.randn(1, *latent_shape, device=device, dtype=dtype)

    idx_counter = 0
    for t in model.timesteps:
        optimize_t = (t_range[0] >= t >= t_range[1])

        # Generate codebook
        if optimize_t:
            codebook = torch.randn(K, *xt.shape[1:], device=device, dtype=dtype)
        else:
            codebook = torch.randn(1, *xt.shape[1:], device=device, dtype=dtype)

        # Predict x0
        prompt_embeds = torch.zeros(1, 77, model.pipeline.unet.config.cross_attention_dim or 768, device=device, dtype=dtype)
        noise_pred, _, _ = model.predict_noise(xt, t, prompt_embeds, guidance_scale)
        x0_hat = model.get_x0_hat(xt, noise_pred, t)

        if optimize_t and t >= 1 and idx_counter < len(noise_indices):
            t_indices = noise_indices[idx_counter]
            t_coeffs = coeff_indices[idx_counter] if idx_counter < len(coeff_indices) else []

            best_noise = codebook[t_indices[0]]

            if M > 1 and len(t_coeffs) > 0:
                pursuit_coefs = torch.linspace(0, 1, 2 ** C_bits)
                for m_idx, coeff_idx in enumerate(t_coeffs):
                    if coeff_idx == 0 or m_idx + 1 >= len(t_indices):
                        break
                    pursuit_coef = pursuit_coefs[coeff_idx]
                    pursuit_noise = codebook[t_indices[m_idx + 1]]
                    best_noise = best_noise * (pursuit_coef ** 0.5) + pursuit_noise * ((1 - pursuit_coef) ** 0.5)
                    best_noise = best_noise / best_noise.std()

            idx_counter += 1
        else:
            best_noise = codebook[0]

        xt = model.ddcm_step(xt, x0_hat, noise_pred, t, best_noise.unsqueeze(0), eta=1.0)

    return model.decode_image(xt)
