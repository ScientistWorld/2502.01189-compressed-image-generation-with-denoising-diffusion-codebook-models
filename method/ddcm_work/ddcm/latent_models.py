import os
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from typing import Optional, Tuple, Union

# Force offline mode to prevent any network calls
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HOME'] = os.environ.get('HF_HOME', '/home/user/data/shared/hf_cache')
os.environ['TRANSFORMERS_CACHE'] = os.environ.get('TRANSFORMERS_CACHE', '/home/user/data/shared/hf_cache')


def _load_state_dict_from_pickle_zip(filepath: str) -> dict:
    """Load a state dict from a pickle-in-zip file (HuggingFace hub cache format).

    The Manojb/stable-diffusion-2-1-base model uses this format where weights
    are stored in a zip with archive/data.pkl containing storage refs.
    Newer PyTorch/diffusers versions can't resolve these refs automatically.
    This function extracts the pickle data and resolves storage refs manually.
    """
    import zipfile
    import pickle
    import io

    with zipfile.ZipFile(filepath, 'r') as z:
        pkl_data = z.read('archive/data.pkl')

    # Storage type mapping
    dtype_map = {
        'FloatStorage': torch.float32,
        'HalfStorage': torch.float16,
        'BFloat16Storage': torch.bfloat16,
        'IntStorage': torch.int32,
        'LongStorage': torch.int64,
        'ByteStorage': torch.uint8,
        'CharStorage': torch.int8,
        'BoolStorage': torch.bool,
        'DoubleStorage': torch.float64,
    }

    class StorageResolver:
        def __init__(self):
            self.storages = {}
        def persistent_load(self, saved_id, elements):
            typ, data, pos, size = saved_id
            if typ == 'storage':
                dtype_name = elements[pos]
                dtype = dtype_map.get(dtype_name, torch.float32)
                storage = torch.storage.TypedStorage(dtype=dtype, device='cpu')
                key = len(self.storages)
                self.storages[key] = (storage, size)
                return storage
            elif typ == 'nested_storage':
                return elements[pos]
            else:
                raise RuntimeError(f"Unknown persistent load type: {typ}")

    resolver = StorageResolver()
    bio = io.BytesIO(pkl_data)
    state_dict = pickle.load(bio, persistent_load=resolver.persistent_load)
    return state_dict


def _load_unet_from_cache(hub_dir: str, device: torch.device, float16: bool) -> torch.nn.Module:
    """Load UNet from hub cache, handling pickle-in-zip format."""
    from diffusers import UNet2DConditionModel

    snapshot = os.path.join(hub_dir, 'snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c')
    unet_path = os.path.join(snapshot, 'unet')

    # Try safetensors first (if we converted it)
    safetensors_path = os.path.join(unet_path, 'diffusion_pytorch_model.safetensors')
    bin_path = os.path.join(unet_path, 'diffusion_pytorch_model.bin')

    if os.path.exists(safetensors_path):
        print(f"  Loading UNet from safetensors: {safetensors_path}")
        import safetensors.torch
        state_dict = safetensors.torch.load_file(safetensors_path)
    elif os.path.exists(bin_path):
        # Try as pickle-in-zip format
        import zipfile
        with zipfile.ZipFile(bin_path, 'r') as z:
            header = z.read('archive/data.pkl')[:20]
        if header[:2] == b'\x80\x02':  # pickle protocol 2
            print(f"  Loading UNet from pickle-in-zip: {bin_path}")
            state_dict = _load_state_dict_from_pickle_zip(bin_path)
        else:
            # Try regular torch.load
            print(f"  Loading UNet from bin: {bin_path}")
            state_dict = torch.load(bin_path, map_location='cpu')
    else:
        raise FileNotFoundError(f"No UNet weights found in {unet_path}")

    config_path = os.path.join(unet_path, 'config.json')
    if os.path.exists(config_path):
        import json
        with open(config_path) as f:
            config = json.load(f)
        # Resolve symlink for config
        pass

    # Load using diffusers' from_config + load_state_dict
    model = UNet2DConditionModel.from_pretrained(hub_dir, subfolder='unet')
    model.load_state_dict(state_dict)
    model = model.to(device)
    if float16:
        model = model.half()
    return model


def _load_vae_from_cache(hub_dir: str, device: torch.device, float16: bool) -> torch.nn.Module:
    """Load VAE from hub cache."""
    from diffusers import AutoencoderKL

    snapshot = os.path.join(hub_dir, 'snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c')
    vae_path = os.path.join(snapshot, 'vae')

    bin_path = os.path.join(vae_path, 'diffusion_pytorch_model.bin')
    if os.path.exists(bin_path):
        import zipfile
        with zipfile.ZipFile(bin_path, 'r') as z:
            header = z.read('archive/data.pkl')[:20]
        if header[:2] == b'\x80\x02':
            print(f"  Loading VAE from pickle-in-zip: {bin_path}")
            state_dict = _load_state_dict_from_pickle_zip(bin_path)
        else:
            state_dict = torch.load(bin_path, map_location='cpu')
    else:
        raise FileNotFoundError(f"No VAE weights found in {vae_path}")

    model = AutoencoderKL.from_pretrained(hub_dir, subfolder='vae')
    model.load_state_dict(state_dict)
    model = model.to(device)
    if float16:
        model = model.half()
    return model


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

        # Load pipeline normally - diffusers handles the subfolders
        # But first check if we need to convert pickle-zip weights
        self._ensure_converted_weights()

        self.model = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.float16 else torch.float32,
            token=self.token).to(self.device)

        self.model.scheduler = DDIMWrapper(model_id=self.model_id, device=self.device,
                                           eta=1.0, float16=self.float16, token=self.token)

        self.model.scheduler.set_timesteps(self.num_timesteps, device=self.device)
        if self.compile:
            try:
                self.model.unet = torch.compile(self.model.unet, mode="reduce-overhead", fullgraph=True)
            except Exception as e:
                print(f"Error compiling model: {e}")

    def _ensure_converted_weights(self):
        """Convert pickle-in-zip weights to safetensors if needed."""
        try:
            import safetensors.torch
            HAS_SAFETENSORS = True
        except ImportError:
            HAS_SAFETENSORS = False
            print("  WARNING: safetensors not installed. Model loading may fail.")

        hub_dir = os.environ.get('HF_HOME', '/home/user/data/shared/hf_cache')
        model_hub_dir = os.path.join(hub_dir, f'hub/models--{self.model_id.replace("/", "--")}')
        snapshot = os.path.join(model_hub_dir, 'snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c')

        for subdir in ['unet', 'vae']:
            dir_path = os.path.join(snapshot, subdir)
            safetensors_path = os.path.join(dir_path, 'diffusion_pytorch_model.safetensors')
            bin_path = os.path.join(dir_path, 'diffusion_pytorch_model.bin')

            if os.path.exists(safetensors_path):
                print(f"  {subdir}: already converted (safetensors exists)")
                continue

            if not os.path.exists(bin_path):
                print(f"  {subdir}: no .bin file found, skipping conversion")
                continue

            # Check if it's pickle-in-zip format
            import zipfile
            try:
                with zipfile.ZipFile(bin_path, 'r') as z:
                    header = z.read('archive/data.pkl')[:5]
                is_pickle_zip = header[:2] == b'\x80\x02'
            except Exception:
                is_pickle_zip = False

            if not is_pickle_zip:
                print(f"  {subdir}: not pickle-zip format, skipping conversion")
                continue

            if not HAS_SAFETENSORS:
                print(f"  {subdir}: pickle-zip format but safetensors not available. WILL FAIL!")
                continue

            print(f"  {subdir}: converting from pickle-zip to safetensors...")
            try:
                state_dict = _load_state_dict_from_pickle_zip(bin_path)
                safetensors.torch.save_file(state_dict, safetensors_path)
                size_mb = os.path.getsize(safetensors_path) / (1024 * 1024)
                print(f"  {subdir}: conversion complete ({size_mb:.1f} MB safetensors)")
            except Exception as e:
                print(f"  {subdir}: conversion FAILED: {e}")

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
    fallback_model_id = None
    if os.path.isdir(model_id):
        effective_model_id = model_id
        print(f"Loading model from local path: {model_id}")
    elif 'stabilityai' in model_id and 'stable-diffusion-2-1' in model_id:
        fallback_model_id = '/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base'
        effective_model_id = model_id
    else:
        effective_model_id = model_id

    try:
        pipeline = StableDiffWrapper(model_id=effective_model_id, timesteps=timesteps, device=device,
                                     float16=float16, token=token, compile=compile)
    except Exception as e:
        if fallback_model_id and effective_model_id != fallback_model_id:
            print(f"Failed to load {effective_model_id}, trying fallback {fallback_model_id}: {e}")
            pipeline = StableDiffWrapper(model_id=fallback_model_id, timesteps=timesteps, device=device,
                                         float16=float16, token=token, compile=compile)
        else:
            raise

    pipeline = pipeline.to(device)
    image_size = pipeline.get_image_size()
    return pipeline, image_size
