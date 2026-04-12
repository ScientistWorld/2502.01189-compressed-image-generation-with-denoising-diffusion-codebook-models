import os
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from typing import Optional, Tuple, Union

# Force offline mode to prevent any network calls
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HOME'] = os.environ.get('HF_HOME', '/home/user/data/shared/hf_cache')
os.environ['TRANSFORMERS_CACHE'] = os.environ.get('HF_HOME', '/home/user/data/shared/hf_cache')


class PipelineWrapper(torch.nn.Module):
    def __init__(self, model_id: str,
                 timesteps: int,
                 device: torch.device,
                 float16: bool = False,
                 compile: bool = False,
                 token: Optional[str] = None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.model_id = model_id
        self.num_timesteps = timesteps
        self.device = device
        self.float16 = float16
        self.token = token
        self.compile = compile
        self.model = None

    @property
    def timesteps(self) -> torch.Tensor:
        return self.model.scheduler.timesteps

    @property
    def dtype(self) -> torch.dtype:
        if self.model is None:
            raise AttributeError("Model is not initialized.")
        return self.model.unet.dtype

    def get_x_0_hat(self, xt: torch.Tensor, epst: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return self.model.scheduler.get_x_0_hat(xt, epst, timestep)

    def finish_step(self, xt: torch.Tensor, pred_x0: torch.Tensor, epst: torch.Tensor,
                    timestep: torch.Tensor, variance_noise: torch.Tensor,
                    **kwargs) -> torch.Tensor:
        return self.model.scheduler.finish_step(xt, pred_x0, epst, timestep, variance_noise, **kwargs)

    def get_variance(self, timestep: torch.Tensor) -> torch.Tensor:
        return self.model.scheduler.get_variance(timestep)

    def set_timesteps(self, timesteps: int, device: torch.device) -> None:
        self.model.scheduler.set_timesteps(timesteps, device=device)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def decode_image(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def encode_prompt(self, prompt: torch.Tensor, negative_prompt=None) -> Tuple[torch.Tensor, torch.Tensor]:
        pass

    def get_epst(self, xt: torch.Tensor, t: torch.Tensor, prompt_embeds: torch.Tensor,
                 guidance_scale: Optional[float] = None, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pass

    def get_image_size(self) -> Tuple[int, int]:
        return self.model.unet.config.sample_size * self.model.vae_scale_factor

    def get_noise_shape(self, imsize: Union[int, Tuple[int]], batch_size: int) -> Tuple[int, ...]:
        if isinstance(imsize, int):
            imsize = (imsize, imsize)
        variance_noise_shape = (batch_size,
                                self.model.unet.config.in_channels,
                                imsize[-2],
                                imsize[-1])
        return variance_noise_shape

    def get_latent_shape(self, orig_image_shape: Union[int, Tuple[int, int]]) -> Tuple[int, ...]:
        if isinstance(orig_image_shape, int):
            orig_image_shape = (orig_image_shape, orig_image_shape)
        return (self.model.unet.config.in_channels,
                orig_image_shape[0] // self.model.vae_scale_factor,
                orig_image_shape[1] // self.model.vae_scale_factor)

    def get_pre_kwargs(self, **kwargs) -> dict:
        return {}


class StableDiffWrapper(PipelineWrapper):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        print(f"Loading Stable Diffusion pipeline from {self.model_id}")
        print(f"  HF_HOME: {os.environ.get('HF_HOME', 'default')}")

        self._ensure_converted_weights()

        # Force use_safetensors=True to avoid pickle loading issues with torch>=2.6
        # All weights are already available as .safetensors in the hub cache
        self.model = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.float16 else torch.float32,
            token=self.token,
            use_safetensors=True).to(self.device)

        self.model.scheduler = DDIMWrapper(model_id=self.model_id, device=self.device,
                                           eta=1.0, float16=self.float16, token=self.token)

        self.model.scheduler.set_timesteps(self.num_timesteps, device=self.device)
        if self.compile:
            try:
                self.model.unet = torch.compile(self.model.unet, mode="reduce-overhead", fullgraph=True)
            except Exception as e:
                print(f"Error compiling model: {e}")

    def _ensure_converted_weights(self):
        """Verify safetensors files exist and remove any stray .bin pickle files.

        Safetensors is the primary format for all model weights. Any stale .bin
        files in the model directories are removed to prevent diffusers from
        attempting pickle loading (which fails with torch>=2.6 due to CVE-2025-32434).
        """
        hub_dir = os.environ.get('HF_HOME', '/home/user/data/shared/hf_cache')

        # Resolve the model cache path (handles both model IDs and local paths)
        # The model files are at: hub_dir/hub/models--{model_id}/snapshots/{hash}/
        # OR directly at hub_dir/models--{model_id}/ (top-level layout)
        model_name = self.model_id.replace("/", "--")
        for candidate_base in [
            os.path.join(hub_dir, 'hub', f'models--{model_name}'),
            os.path.join(hub_dir, f'models--{model_name}'),
        ]:
            if os.path.isdir(candidate_base):
                model_base = candidate_base
                break
        else:
            model_base = hub_dir

        components = {
            'unet': 'diffusion_pytorch_model',
            'vae': 'diffusion_pytorch_model',
            'text_encoder': 'model',
        }

        for subdir, prefix in components.items():
            safetensors_path = os.path.join(model_base, subdir, f'{prefix}.safetensors')

            if os.path.exists(safetensors_path):
                size_mb = os.path.getsize(safetensors_path) / (1024 * 1024)
                print(f"  {subdir}: safetensors OK ({size_mb:.0f} MB)")
            else:
                print(f"  {subdir}: WARNING - safetensors NOT FOUND at {safetensors_path}")

            # Also check snapshot subdirectory
            snapshot_base = os.path.join(model_base, 'snapshots')
            if os.path.isdir(snapshot_base):
                for snap in os.listdir(snapshot_base):
                    snap_subdir = os.path.join(snapshot_base, snap, subdir)
                    if os.path.isdir(snap_subdir):
                        sf_path = os.path.join(snap_subdir, f'{prefix}.safetensors')
                        if os.path.exists(sf_path) and not os.path.exists(safetensors_path):
                            size_mb = os.path.getsize(sf_path) / (1024 * 1024)
                            print(f"  {subdir}: safetensors OK in snapshot ({size_mb:.0f} MB)")

            # Remove any stray .bin files in the model subdirectory
            model_subdir = os.path.join(model_base, subdir)
            if os.path.isdir(model_subdir):
                for fname in os.listdir(model_subdir):
                    if fname.endswith('.bin'):
                        bin_path = os.path.join(model_subdir, fname)
                        try:
                            print(f"  {subdir}: removing stale .bin file: {bin_path}")
                            os.remove(bin_path)
                        except Exception as e:
                            print(f"  {subdir}: could not remove {bin_path}: {e}")

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return (self.model.vae.encode(x).latent_dist.mode() * self.model.vae.config.scaling_factor)

    def decode_image(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.device:
            orig_device = self.model.vae.device
            self.model.vae.to(x.device)
            ret = self.model.vae.decode(x / self.model.vae.config.scaling_factor).sample.clamp(-1, 1)
            self.model.vae.to(orig_device)
            return ret
        return self.model.vae.decode(x / self.model.vae.config.scaling_factor).sample.clamp(-1, 1)

    def encode_prompt(self, prompt: torch.Tensor, negative_prompt=None) -> Tuple[torch.Tensor, torch.Tensor]:
        do_cfg = (negative_prompt is not None) or prompt != ""

        prompt_embeds, negative_prompt_embeds = self.model.encode_prompt(
            prompt, self.device, 1,
            do_cfg,
            negative_prompt,
        )

        if do_cfg:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        return prompt_embeds

    def get_epst(self, xt: torch.Tensor, t: torch.Tensor, prompt_embeds: torch.Tensor,
                 guidance_scale: Optional[float] = None, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        do_cfg = prompt_embeds.shape[0] > 1
        xt = torch.cat([xt] * 2) if do_cfg else xt

        noise_pred = self.model.unet(xt, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]

        if do_cfg:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            return noise_pred, noise_pred_uncond, noise_pred_text
        return noise_pred, noise_pred, None


class SchedulerWrapper(torch.nn.Module):
    def __init__(self, model_id: str, device: torch.device,
                 float16: bool = False, token: Optional[str] = None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.model_id = model_id
        self.device = device
        self.float16 = float16
        self.token = token
        self.scheduler = None

    @property
    def timesteps(self) -> torch.Tensor:
        return self.scheduler.timesteps

    def set_timesteps(self, timesteps: int, device: torch.device) -> None:
        self.scheduler.set_timesteps(timesteps, device=device)
        if self.scheduler.timesteps[0] == 1000:
            self.scheduler.timesteps -= 1

    def get_x_0_hat(self, xt: torch.Tensor, epst: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        pass

    def finish_step(self, xt: torch.Tensor, pred_x0: torch.Tensor, epst: torch.Tensor,
                    timestep: torch.Tensor, variance_noise: torch.Tensor,
                    eta=None) -> torch.Tensor:
        pass

    def get_variance(self, timestep: torch.Tensor) -> torch.Tensor:
        pass


class DDIMWrapper(SchedulerWrapper):
    def __init__(self, eta, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.scheduler = DDIMScheduler.from_pretrained(
            self.model_id, subfolder="scheduler",
            torch_dtype=torch.float16 if self.float16 else torch.float32,
            token=self.token,
            device=self.device, timestep_spacing='linspace')
        self.eta = eta

    def get_x_0_hat(self, xt: torch.Tensor, epst: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        beta_prod_t = 1 - alpha_prod_t
        if self.scheduler.config.prediction_type == 'epsilon':
            pred_original_sample = (xt - beta_prod_t ** (0.5) * epst) / alpha_prod_t ** (0.5)
        elif self.scheduler.config.prediction_type == 'v_prediction':
            pred_original_sample = (alpha_prod_t ** 0.5) * xt - (beta_prod_t ** 0.5) * epst

        return pred_original_sample

    def finish_step(self, xt: torch.Tensor, pred_x0: torch.Tensor, epst: torch.Tensor,
                    timestep: torch.Tensor, variance_noise: torch.Tensor,
                    eta=None) -> torch.Tensor:
        if eta is None:
            eta = self.eta
        prev_timestep = timestep - self.scheduler.config.num_train_timesteps // \
            self.scheduler.num_inference_steps
        alpha_prod_t = self.scheduler.alphas_cumprod[timestep]
        alpha_prod_t_prev = self._get_alpha_prod_t_prev(prev_timestep)
        beta_prod_t = 1 - alpha_prod_t

        variance = self.get_variance(timestep)
        std_dev_t = eta * variance ** (0.5)

        if self.scheduler.config.prediction_type == 'epsilon':
            model_output_direction = epst
        elif self.scheduler.config.prediction_type == 'v_prediction':
            model_output_direction = (alpha_prod_t**0.5) * xt + (beta_prod_t**0.5) * epst

        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2) ** (0.5) * model_output_direction
        prev_sample = alpha_prod_t_prev ** (0.5) * pred_x0 + pred_sample_direction

        if eta > 0:
            sigma_z = std_dev_t * variance_noise
            prev_sample = prev_sample + sigma_z

        return prev_sample

    def get_variance(self, timestep: torch.Tensor) -> torch.Tensor:
        prev_timestep = timestep - self.scheduler.config.num_train_timesteps // \
            self.scheduler.num_inference_steps
        variance = self.scheduler._get_variance(timestep, prev_timestep)
        return variance

    def _get_alpha_prod_t_prev(self, prev_timestep: torch.Tensor) -> torch.Tensor:
        return self.scheduler.alphas_cumprod[prev_timestep] if prev_timestep >= 0 \
            else self.scheduler.final_alpha_cumprod


def load_model(model_id: str, timesteps: int,
               device: torch.device,
               float16: bool = False, token: Optional[str] = None,
               compile: bool = False) -> PipelineWrapper:
    # The model files are at:
    #   /home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/
    # (top-level layout, not under hub/ subdirectory).
    # We detect whether model_id is a valid local path.
    hub_dir = os.environ.get('HF_HOME', '/home/user/data/shared/hf_cache')

    # Normalize: handle both "/path/to/hub/models--X" and "models--X" formats
    model_id_for_dir = model_id.replace("/", "--")
    for candidate_base in [
        model_id,  # absolute path passed directly
        os.path.join(hub_dir, model_id_for_dir),  # hub_dir + model name
        os.path.join(hub_dir, 'hub', model_id_for_dir),  # legacy hub/ subdir
    ]:
        model_index = os.path.join(candidate_base, 'model_index.json')
        if os.path.isfile(model_index):
            effective_model_id = candidate_base
            print(f"Loading model from: {effective_model_id}")
            break
        # Also check for safetensors in subdirs (model downloaded but model_index not written)
        for sub in ['unet', 'vae', 'text_encoder']:
            safetensors = os.path.join(candidate_base, sub, f'{sub if sub != "text_encoder" else "model"}.safetensors')
            # Handle text_encoder naming: check model.safetensors too
            if sub == 'text_encoder':
                safetensors = os.path.join(candidate_base, sub, 'model.safetensors')
            if os.path.exists(safetensors):
                effective_model_id = candidate_base
                print(f"Loading model from (safetensors found): {effective_model_id}")
                break
    else:
        # Fallback: use model_id as-is (HuggingFace will resolve)
        effective_model_id = model_id
        print(f"Loading model from (fallback): {effective_model_id}")

    pipeline = StableDiffWrapper(model_id=effective_model_id, timesteps=timesteps, device=device,
                                 float16=float16, token=token, compile=compile)
    pipeline = pipeline.to(device)
    image_size = pipeline.get_image_size()
    return pipeline, image_size