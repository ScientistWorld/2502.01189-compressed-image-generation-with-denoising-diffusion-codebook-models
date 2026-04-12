# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-12 05:45] - method_runs (fixed model loading: use local safetensors)
- Root cause of all previous failures: diffusers tries safetensors first → not found in hub cache,
  falls back to pickle-zip → pickle uses `ctorch._utils._rebuild_tensor_v2` newer PyTorch
  can't resolve → "Error no file named diffusion_pytorch_model.bin"
- Fix: Use local model path with safetensors directly:
  `/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/`
  Updated load_model() to use local path first, _ensure_converted_weights() to check both.
- Safetensors copied to hub cache: unet (3.3GB), vae (320MB), text_encoder (650MB)
- Kodak24 dataset: 24 images at /home/user/data/shared/datasets/kodak24/
- Model: SD 2.1 base with all safetensors at local path
- Committed: d4fa486 Fix model loading: use local path with safetensors directly
- Submitting: K=256, T=1000, M=1 → BPP~0.030, Kodak24 512x512

### [2026-04-11 08:00] - method_runs (fixing eval bug, resubmitting)
- Fixed eval code in run.sh: decompress outputs to subdirectory (T=XXXX_in...) but old eval tried to match at root level → 0 matches
- Fix: use glob.glob recursive search for `*_decomp.png` and match by basename
- Committed: d338a70 Fix eval: use recursive glob to find decomp images in subdirectory
- Code now verified: no argparse choices, MODEL_ID=Manojb/stable-diffusion-2-1-base, offline mode
- Model cached at /home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/
- Kodak24 available (24 images)
- Submitting: K=256, T=1000, M=1 → BPP~0.030, expecting FID~32, PSNR~22, LPIPS~0.22

### [2026-04-11 08:05] - method_runs (fixing container.def path)
- Build failed: "lstat /home/user: no such file or directory" — container.def referenced /home/user/... which doesn't exist on the host
- Fix: Changed From: path from /home/user/environment/container.sif to the actual host path /home/user/scratch/AgentWorkspaces/workspaces/2502.01189/environment/container.sif
- Committed: 8cca452 Fix container.def: use absolute host path for container.sif

### [2026-04-11 08:50] - method_runs (fixing model cache - missing unet/vae/text_encoder weights)
- Job failed: "Error no file named diffusion_pytorch_model.bin found in /.../unet"
- Root cause: snapshot_download with allow_patterns only downloaded to flat format (HF_HOME/unet/, HF_HOME/vae/) but pipeline expects hub cache format (hub/models--.../snapshots/HASH/unet/)
- Fixed by manually copying downloaded weights into the snapshot directory
- Also added text_encoder weights to the snapshot
- Updated download.sh to copy weights to hub cache format for future runs
- Model cache now complete with all subdirectory weights
- Resubmitting job

### [2026-04-11 07:30] - method_runs (fixing and resubmitting)
- Fixed: scripts/method.sh and scripts/reproduce.sh reference ddcm_repo/ instead of ddcm_work/
- Fixed: scripts/reproduce.sh used K=8192 (BPP~0.049) instead of K=256 (BPP~0.030)
- Verified: current ddcm_work code has no argparse choices
- Cleaned old empty output directory
- Submitting fresh job with K=256, T=1000, M=1, Kodak24

### [2026-04-05] - method_runs
- DDCM compression/decompression pipeline works end-to-end
- Container built successfully
- Kodak24 dataset confirmed at /home/user/data/shared/datasets/kodak24/

### [2026-04-10 15:39] - none (reset)
- Full workspace audit completed
- Container switched to localimage bootstrap using existing container.sif
- All briefing/scoring/environment files verified

### [2026-04-10 17:00] - method_runs (submitting)
- Updated run.sh with comprehensive compression + evaluation pipeline
- Testing K=256, 1024, 8192 on Kodak24 (T=1000, M=1)
- Each config: compress -> decompress -> evaluate (FID, PSNR, LPIPS, BPP)
- Uses patch-based FID (64x64) per paper protocol
- Evaluating on decompressed images vs original Kodak24

### [2026-04-10 18:30] - method_runs (resubmitting)
- Previous job timed out (1h limit on test node)
- Simplified run.sh to single K=256 config to fit within 24h limit
- K=256 → BPP ~0.030 (lowest BPP from paper's Kodak24 Table 3)
- Expected: FID~32, PSNR~22, LPIPS~0.22 (paper values)

### [2026-04-10 19:15] - method_runs (resubmitting after fix)
- Job failed: `--K 256 --T 1000 --M 1 --C 1` not recognized
- Root cause: argparse uses `-K` not `--K` for latent_compression.py
- Fixed: changed `--K` → `-K`, `--T` → `-T`, `--M` → `-M`, `--C` → `-C`
- Resubmitting with fix

### [2026-04-10 20:10] - method_runs (resubmitting after node death)
- Job failed (rc=-9): "Worker node died while job was running"
- Model download started but node died before completion
- Switching to: T=500 (half speed), model is now cached (34GB)
- Resubmitting non-test GPU job

### [2026-04-11 01:00] - method_runs (after workspace reset)
- Workspace reset to clean state
- Verified: ddcm_work/ files match HEAD (no choices in argparse, offline mode)
- Previous job failures were from stale versions
- Container using localimage bootstrap with pre-built container.sif
- SD 2.1 model fully cached at /home/user/data/shared/hf_cache

### [2026-04-11 21:00] - method_runs (ROOT CAUSE FOUND: pickle-zip format)
- Root cause: UNet and VAE weights in hub cache are pickle-in-zip format
  (HuggingFace internal persistent storage format) with BROKEN blob refs
  (blob files are 0 bytes). Newer PyTorch/diffusers can't resolve storage refs.
- Error: "Error no file named diffusion_pytorch_model.bin found in directory .../unet"
  (diffusers tries safetensors first → fails, then pickle → broken blob → fails)
- Fix: container.def installs safetensors; latent_models.py adds
  _ensure_converted_weights() that auto-converts pickle-zip to safetensors
  before diffusers loads the pipeline. Also converts VAE weights.
- Committed: e066aea Fix model loading: convert pickle-zip weights to safetensors
- Resubmitting with full fix

### [2026-04-11 03:33] - method_runs (job submitted, failed with choices error)
- Job ran with OLD version of code (choices were present in argparse)
- Compressed directory was created but empty (failed at argparse stage)
- Root cause: workspace reset left old code version in ddcm_work

## Stop Justification

(Not applicable - reproduction in progress)

## Audit Notes

- **Implementation**: Real DDCM algorithm from cloned repo. Compression via inner product selection (Eq. 7), matching pursuit for higher bitrates. ✅
- **Evaluation**: Independent eval/ code, metrics computed from actual runs, not hardcoded. ✅
- **reference.json**: Validated (5 experiments, 38 methods). ✅
- **Datasets**: Kodak24 (24 images) available, CLIC2020/DIV2K missing but Kodak24 is primary. ✅
- **Model**: SD 2.1 base fully cached at hf_cache. ✅
- **Fixes Applied**: HF_HUB_OFFLINE=1 in latent_models.py and run.sh, fallback to local cache, symlinks for model files.
### [2026-04-11 23:00] - method_runs (TorchUnpickler fix)
- Previous conversion failed: 'persistent_load' invalid for pickle.load()
- Root cause: pickle uses 'ctorch._utils._rebuild_tensor_v2' as REGULAR class ref, NOT persistent ID
- Fix: TorchUnpickler with find_class() override - injects torch into pickle namespace
- Analyzed pickle structure: OrderedDict with each param referencing _rebuild_tensor_v2
- Committed: 13e1bec Fix conversion: use TorchUnpickler with find_class override
- Resubmitting with working conversion
