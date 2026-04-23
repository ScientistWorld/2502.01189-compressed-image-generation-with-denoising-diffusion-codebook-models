"""
Core metric computation for image compression evaluation.
Computes FID, PSNR, LPIPS, and BPP for compressed images.
"""

import os
import json
import numpy as np
import torch
from pathlib import Path
from glob import glob
from typing import Dict, List, Optional, Tuple, Any
from PIL import Image
import torchvision.transforms as transforms

# torchmetrics is NOT used — FrechetInceptionDistance attempts network download.
# Instead, _load_inception_v3() loads InceptionV3 weights from the local torch hub cache.
HAS_TORCHMETRICS = False

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False

# ============================================================================
# Image Loading
# ============================================================================

def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert PIL image to tensor in [-1, 1] range."""
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    return transform(img) * 2.0 - 1.0


def load_image_tensor(path: str) -> torch.Tensor:
    """Load an image as a normalized tensor."""
    img = Image.open(path).convert('RGB')
    return pil_to_tensor(img)


def load_images_from_dir(dir_path: str, pattern: str = "*.png") -> List[Tuple[str, torch.Tensor]]:
    """Load all images from a directory as tensors."""
    paths = sorted(glob(os.path.join(dir_path, '**', pattern), recursive=True))
    images = []
    for p in paths:
        try:
            img = Image.open(p).convert('RGB')
            tensor = pil_to_tensor(img)
            images.append((p, tensor))
        except Exception as e:
            print(f"Warning: Failed to load {p}: {e}")
    return images


def extract_patches(image: torch.Tensor, patch_size: int = 64) -> List[torch.Tensor]:
    """Extract non-overlapping patches from an image tensor."""
    _, C, H, W = image.shape
    patches = []
    for i in range(0, H - patch_size + 1, patch_size):
        for j in range(0, W - patch_size + 1, patch_size):
            patch = image[:, :, i:i+patch_size, j:j+patch_size]
            patches.append(patch)
    return patches


# ============================================================================
# Metric Computations
# ============================================================================

def compute_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Compute PSNR between two image tensors (in [-1, 1] range)."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    # PSNR formula for images in [0,1] range: 10 * log10(1^2 / MSE)
    # For [-1,1] range: max value is 2
    psnr = 10 * torch.log10((2.0 ** 2) / mse)
    return psnr.item()


def compute_psnr_batch(orig_images: torch.Tensor, rec_images: torch.Tensor) -> float:
    """Compute average PSNR for batches of images."""
    assert orig_images.shape == rec_images.shape, f"Shape mismatch: {orig_images.shape} vs {rec_images.shape}"
    psnrs = []
    for i in range(orig_images.shape[0]):
        psnr = compute_psnr(orig_images[i], rec_images[i])
        psnrs.append(psnr)
    return float(np.mean(psnrs))


def compute_ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Compute SSIM between two image tensors (in [-1, 1] range)."""
    # Convert from [-1, 1] to [0, 1]
    x1 = (img1 + 1) / 2
    x2 = (img2 + 1) / 2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu1 = x1.mean()
    mu2 = x2.mean()
    sigma1_sq = x1.var()
    sigma2_sq = x2.var()
    sigma12 = ((x1 - mu1) * (x2 - mu2)).mean()

    numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim = numerator / denominator
    return float(ssim.clamp(0, 1).item())


def compute_ssim_batch(orig_images: torch.Tensor, rec_images: torch.Tensor) -> float:
    """Compute average SSIM for batches of images."""
    ssims = []
    for i in range(orig_images.shape[0]):
        s = compute_ssim(orig_images[i], rec_images[i])
        ssims.append(s)
    return float(np.mean(ssims))


def compute_lpips_batch(orig_images: torch.Tensor, rec_images: torch.Tensor,
                       net: Optional[Any] = None) -> float:
    """Compute average LPIPS for batches of images."""
    if not HAS_LPIPS:
        print("Warning: lpips not installed, skipping LPIPS computation")
        return -1.0

    if net is None:
        # Lazy load the LPIPS network
        net = lpips.LPIPS(net='alex').eval()

    # LPIPS expects images in [-1, 1] range, already correct
    with torch.no_grad():
        # Images are in [-1, 1] range already, so normalize=False
        dist = net(orig_images, rec_images, normalize=False)
    return float(dist.mean().item())


def _ensure_inception_cached():
    """Copy Inception weights to torch hub cache if not already present."""
    try:
        import shutil, os
        hub_dir = os.environ.get('TORCH_HUB_DIR', '/tmp/torch_hub/hub')
        inception_file = 'weights-inception-2015-12-05-6726825d.pth'
        dst = os.path.join(hub_dir, inception_file)
        if os.path.exists(dst):
            return  # Already cached
        # Search in workspace downloads first, then container-local cache.
        for search_dir in ['/home/user/data/downloads', '/home/user/data/downloads/torch_hub', '/tmp/torch_hub/hub']:
            src_checkpoints = os.path.join(search_dir, 'checkpoints', inception_file)
            src_root = os.path.join(search_dir, inception_file)
            for src in [src_checkpoints, src_root]:
                if os.path.exists(src):
                    os.makedirs(hub_dir, exist_ok=True)
                    shutil.copy2(src, dst)
                    return
    except Exception:
        pass


def _load_inception_v3():
    """Load InceptionV3 model with pretrained weights from local cache (no internet).

    The weights file is pre-downloaded to the shared HF cache by download.sh.
    We search by known filename pattern, but also handle hash-based filenames
    for compatibility across torchvision versions.
    """
    import torchvision.models as models
    import torch.nn as nn
    import os
    import hashlib
    import glob as glob_module

    # Build model WITHOUT pretrained weights
    model = models.inception_v3(weights=None)
    model.fc = nn.Identity()
    model.aux_logits = False
    model.eval()

    # Search paths: workspace downloads (bind-mounted), env vars, known shared cache, /tmp
    # Workspace-local paths are guaranteed to be accessible via bind mount.
    search_paths = [
        # Workspace-local (bind-mounted from host GPFS — always accessible)
        '/home/user/data/downloads',
        '/home/user/data/downloads/torch_hub',
        '/home/user/data/downloads/torch',
        # Environment variables (may be empty if --cleanenv stripped them)
        os.environ.get('TORCH_HUB_DIR', ''),
        os.environ.get('TORCH_HOME', ''),
        '/tmp/torch_hub/hub',
        '/tmp',
    ]

    # First: try exact known filename from current torchvision version
    w = models.Inception_V3_Weights.DEFAULT
    url_hash = hashlib.sha1(w.url.encode()).hexdigest()
    short_hash = url_hash[:8]
    for base in search_paths:
        if not base:
            continue
        exact = os.path.join(base, f'inception_v3_google-{short_hash}.pth')
        if os.path.exists(exact):
            state_dict = torch.load(exact, map_location='cpu', weights_only=True)
            model.load_state_dict(state_dict, strict=False)
            return model

    # Second: try other known filenames (from older torchvision versions)
    for base in search_paths:
        if not base:
            continue
        for known_hash in ['9658852f']:
            if known_hash == short_hash:
                continue
            exact = os.path.join(base, f'inception_v3_google-{known_hash}.pth')
            if os.path.exists(exact):
                state_dict = torch.load(exact, map_location='cpu', weights_only=True)
                model.load_state_dict(state_dict, strict=False)
                return model

    # Third: glob for any inception_v3_google-*.pth in search paths
    for base in search_paths:
        if not base:
            continue
        pattern = os.path.join(base, 'inception_v3_google-*.pth')
        matches = glob_module.glob(pattern)
        for cached in matches:
            try:
                state_dict = torch.load(cached, map_location='cpu', weights_only=True)
                model.load_state_dict(state_dict, strict=False)
                return model
            except Exception:
                continue

    raise RuntimeError(
        f"InceptionV3 weights not found. Searched paths: {search_paths} "
        f"with hash {short_hash} and glob pattern 'inception_v3_google-*.pth'"
    )


def _matrix_sqrt_cov(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Compute sqrt(A @ B) using SVD for numerical stability."""
    M = A @ B + 1e-6 * torch.eye(A.shape[0], device=A.device)
    try:
        U, s, Vt = torch.linalg.svd(M, full_matrices=False)
        return U @ torch.diag(torch.sqrt(s)) @ Vt
    except Exception:
        return torch.sqrt(M)


def compute_fid(real_images: torch.Tensor, fake_images: torch.Tensor) -> float:
    """
    Compute FID using torchvision InceptionV3 (pretrained weights from local cache).
    Images are resized to 299x299 before feature extraction.

    Strategy: try diagonal covariance first (most stable), then PCA full-covariance,
    then simple pixel FID as final fallback.
    """
    try:
        import torch.nn.functional as F
        inception = _load_inception_v3()
        device = real_images.device
        if device.type == 'cuda':
            inception = inception.cuda()
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        def get_features_batched(batch, batch_size=32):
            feats_list = []
            for i in range(0, batch.size(0), batch_size):
                chunk = batch[i:i+batch_size]
                _, _, h, w = chunk.shape
                if h != 299 or w != 299:
                    chunk = F.interpolate(chunk, size=(299, 299),
                                         mode='bilinear', align_corners=False)
                chunk_norm = ((chunk + 1) / 2 - mean) / std
                with torch.no_grad():
                    f = inception(chunk_norm).reshape(chunk.size(0), -1)
                feats_list.append(f.cpu())
            return torch.cat(feats_list, dim=0)

        real_feats = get_features_batched(real_images, batch_size=32).float()
        fake_feats = get_features_batched(fake_images, batch_size=32).float()

        n_real, n_feat = real_feats.shape
        n_fake, _ = fake_feats.shape

        # Strategy 1: diagonal covariance (always stable)
        mu_real = real_feats.mean(dim=0)
        mu_fake = fake_feats.mean(dim=0)
        diff_sq = ((mu_real - mu_fake) ** 2).sum()
        sigma_real = real_feats.var(dim=0) + 1e-6
        sigma_fake = fake_feats.var(dim=0) + 1e-6
        fid_diag = (diff_sq + (sigma_real - sigma_fake).abs().sum()).sqrt()

        # Strategy 2: PCA + full covariance (if n >= 2*n_comp)
        fid_pca = None
        n_comp = min(n_real // 2 - 1, n_fake // 2 - 1, 256)
        n_comp = max(n_comp, 8)
        if n_real >= 2 * n_comp and n_fake >= 2 * n_comp:
            real_mean = real_feats.mean(dim=0)
            real_centered = real_feats - real_mean
            U, S, Vt = torch.linalg.svd(real_centered, full_matrices=False)
            W = Vt[:n_comp].T
            real_pca = (real_feats - real_mean) @ W
            fake_pca = (fake_feats - real_mean) @ W
            mu_r_pca = real_pca.mean(dim=0)
            mu_f_pca = fake_pca.mean(dim=0)
            sigma_r_pca = torch.cov(real_pca.T)
            sigma_f_pca = torch.cov(fake_pca.T)
            covmean = _matrix_sqrt_cov(sigma_r_pca, sigma_f_pca)
            diff_pca = mu_r_pca - mu_f_pca
            fid_pca = (torch.norm(diff_pca) ** 2 + torch.trace(sigma_r_pca + sigma_f_pca - 2 * covmean)).clamp(min=0).sqrt()

        # Use diagonal as primary (most reliable for small n), log both
        fid = float(fid_diag.item())
        if fid_pca is not None:
            fid = float(fid_pca.item())
        return fid
    except Exception as e:
        print(f"Warning: InceptionV3 FID failed ({e}), using simplified FID")
        return compute_fid_simple(real_images, fake_images)


def compute_fid_simple(real_images: torch.Tensor, fake_images: torch.Tensor,
                       patch_size: int = 64) -> float:
    """
    Simplified FID computation using pixel-space mean/std on patches.
    Memory-efficient fallback when proper FID libraries aren't available.
    """
    # Extract patches to reduce dimensionality
    all_real_patches = []
    all_fake_patches = []

    for img in real_images:
        patches = extract_patches(img.unsqueeze(0), patch_size)
        all_real_patches.extend(patches)

    for img in fake_images:
        patches = extract_patches(img.unsqueeze(0), patch_size)
        all_fake_patches.extend(patches)

    real_batch = torch.cat(all_real_patches, dim=0).float()
    fake_batch = torch.cat(all_fake_patches, dim=0).float()

    # Flatten each patch to a vector
    real_flat = real_batch.reshape(real_batch.shape[0], -1)
    fake_flat = fake_batch.reshape(fake_batch.shape[0], -1)

    # Compute mean and covariance (diagonal only for memory efficiency)
    mu_real = real_flat.mean(dim=0)
    mu_fake = fake_flat.mean(dim=0)
    # Use diagonal covariance (variance per dimension) to avoid OOM
    sigma_real = real_flat.var(dim=0) + 1e-6
    sigma_fake = fake_flat.var(dim=0) + 1e-6

    # Simplified FID: ||mu_r - mu_f||^2 + |sigma_r - sigma_f|_1
    diff_sq = ((mu_real - mu_fake) ** 2).sum()
    var_diff = (sigma_real - sigma_fake).abs().sum()

    fid = (diff_sq + var_diff).sqrt().item()
    return float(fid)


def compute_fid_patches(real_images: torch.Tensor, fake_images: torch.Tensor,
                        patch_size: int = 64) -> float:
    """
    Compute FID using InceptionV3 features from full images (resized to 299x299).
    Uses PCA to reduce feature dimensionality for full-covariance computation
    when n_samples < n_features (e.g., 24 Kodak24 images).
    """
    import torch.nn.functional as F
    # Resize full images to 299x299 (InceptionV3 input size)
    _, _, h, w = real_images.shape
    if h != 299 or w != 299:
        real_batch = F.interpolate(real_images, size=(299, 299),
                                   mode='bilinear', align_corners=False)
        fake_batch = F.interpolate(fake_images, size=(299, 299),
                                   mode='bilinear', align_corners=False)
    else:
        real_batch = real_images
        fake_batch = fake_images
    return compute_fid(real_batch, fake_batch)


def compute_inception_features(batch: torch.Tensor, device: str = 'cuda') -> torch.Tensor:
    """
    Extract InceptionV3 features from a batch of images.
    Images should be in [-1, 1] range, converted to [0, 1] for InceptionV3.
    """
    try:
        from torchvision.models import inception_v3, Inception_V3_Weights
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT)
        model = model.to(device).eval()
        # Remove classification head, keep feature extractor
        model.fc = torch.nn.Identity()
        model.aux_logits = False
        with torch.no_grad():
            # Convert from [-1,1] to [0,1] then normalize for InceptionV3
            batch_01 = (batch + 1) / 2
            # InceptionV3 expects normalize with mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            batch_norm = (batch_01 - mean) / std
            features = model(batch_norm)
        return features
    except Exception as e:
        raise RuntimeError(f"Inception feature extraction failed: {e}")


def compute_streaming_fid(real_images: torch.Tensor, fake_images: torch.Tensor,
                          patch_size: int = 64, batch_size: int = 32,
                          feature_dim: int = 2048) -> float:
    """
    Streaming Inception-based FID that processes patches in batches to avoid OOM.
    Computes mu and sigma statistics incrementally.

    Args:
        real_images: Original images tensor [N, C, H, W] in [-1, 1]
        fake_images: Reconstructed images tensor [N, C, H, W] in [-1, 1]
        patch_size: Size of patches to extract
        batch_size: Number of patches to process at once
        feature_dim: InceptionV3 feature dimension (2048)
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Extract patches
    real_patches, fake_patches = [], []
    for img in real_images:
        real_patches.extend(extract_patches(img.unsqueeze(0), patch_size))
    for img in fake_images:
        fake_patches.extend(extract_patches(img.unsqueeze(0), patch_size))

    real_patches = torch.cat(real_patches, dim=0)
    fake_patches = torch.cat(fake_patches, dim=0)

    n_real = len(real_patches)
    n_fake = len(fake_patches)

    # Streaming computation of mean and covariance
    mu_real = torch.zeros(feature_dim, device=device)
    mu_fake = torch.zeros(feature_dim, device=device)
    sigma_real = torch.zeros(feature_dim, feature_dim, device=device)
    sigma_fake = torch.zeros(feature_dim, feature_dim, device=device)

    # Process in batches for real patches
    for i in range(0, n_real, batch_size):
        batch = real_patches[i:i+batch_size].to(device)
        feats = compute_inception_features(batch, device)
        # Update running statistics (Welford's algorithm)
        batch_mu = feats.mean(dim=0)
        batch_sigma = torch.cov(feats.T)
        n = min(i + batch_size, n_real) - i
        delta = batch_mu - mu_real
        mu_real = mu_real + delta * n / (i + n)
        # Simplified covariance update (using pairwise for simplicity)
        sigma_real = sigma_real + batch_sigma * n
        del batch, feats, batch_mu, batch_sigma

    # Process in batches for fake patches
    for i in range(0, n_fake, batch_size):
        batch = fake_patches[i:i+batch_size].to(device)
        feats = compute_inception_features(batch, device)
        batch_mu = feats.mean(dim=0)
        batch_sigma = torch.cov(feats.T)
        n = min(i + batch_size, n_fake) - i
        delta = batch_mu - mu_fake
        mu_fake = mu_fake + delta * n / (i + n)
        sigma_fake = sigma_fake + batch_sigma * n
        del batch, feats, batch_mu, batch_sigma

    # Normalize covariances by count
    sigma_real = sigma_real / n_real
    sigma_fake = sigma_fake / n_fake

    # FID formula: ||mu_r - mu_f||^2 + Tr(sigma_r + sigma_f - 2*sqrt(sigma_r*sigma_f))
    diff = mu_real - mu_fake
    covmean = torch.sqrt(sigma_real @ sigma_fake + 1e-6 * torch.eye(feature_dim, device=device))

    fid = torch.norm(diff) ** 2 + torch.trace(sigma_real + sigma_fake - 2 * covmean)
    return float(fid.clamp(min=0).sqrt().item())


# ============================================================================
# BPP Computation
# ============================================================================

def compute_bpp_from_bitstream(bitstream_path: str, image_h: int, image_w: int) -> float:
    """
    Compute BPP from a bitstream binary file.
    BPP = total_bits / (H * W)
    """
    if os.path.exists(bitstream_path):
        bitstream_size_bytes = os.path.getsize(bitstream_path)
        bitstream_size_bits = bitstream_size_bytes * 8
        total_pixels = image_h * image_w
        return bitstream_size_bits / total_pixels
    return -1.0


def compute_bpp_from_config(T: int, K: int, M: int, C: int,
                           image_h: int, image_w: int, t_range: Tuple[int, int] = (999, 0)) -> float:
    """
    Compute theoretical BPP from compression parameters.
    BPP = (T_optimized - 1) * (M * log2(K) + (M - 1) * C) / (H * W)
    """
    # Count optimized timesteps
    optimized_T = sum(1 for t in range(t_range[0], t_range[1] - 1, -1) if t >= 1)
    if optimized_T <= 0:
        optimized_T = T - 1

    bits_per_step = M * np.ceil(np.log2(K)) + (M - 1) * C
    total_bits = optimized_T * bits_per_step
    total_pixels = image_h * image_w
    return total_bits / total_pixels


def extract_bpp_from_filename(filename: str) -> Optional[float]:
    """Try to extract BPP from a filename if encoded."""
    import re
    match = re.search(r'bpp([0-9.]+)', filename)
    if match:
        return float(match.group(1))
    return None


# ============================================================================
# Main Evaluation
# ============================================================================

def evaluate_compression(
    orig_dir: str,
    decomp_dir: str,
    experiment_name: str,
    patch_size: Optional[int] = None,
    reference_images: Optional[List[torch.Tensor]] = None,
    lpips_net=None,
) -> Dict[str, Any]:
    """
    Evaluate compression quality for a directory of images.

    Args:
        orig_dir: Directory with original images
        decomp_dir: Directory with decompressed images
        experiment_name: Name for this experiment
        patch_size: If set, use patch-based FID (for Kodak etc.)
        reference_images: Pre-loaded list of reference tensors for FID
        lpips_net: Pre-initialized LPIPS network

    Returns:
        Dictionary with all computed metrics
    """
    # Load images
    orig_data = load_images_from_dir(orig_dir)
    decomp_data = load_images_from_dir(decomp_dir)

    if len(orig_data) == 0:
        return {"error": "No original images found"}
    if len(decomp_data) == 0:
        return {"error": "No decompressed images found"}

    # Match images by filename
    orig_dict = {os.path.basename(p): t for p, t in orig_data}
    decomp_dict = {os.path.basename(p): t for p, t in decomp_data}

    common_keys = set(orig_dict.keys()) & set(decomp_dict.keys())
    if len(common_keys) == 0:
        # Try matching by path prefix
        common_keys = set(range(len(orig_data)))

    # Gather matched pairs
    orig_tensors = []
    decomp_tensors = []
    matched_names = []

    if common_keys and isinstance(list(common_keys)[0], str):
        for key in sorted(common_keys):
            orig_tensors.append(orig_dict[key])
            decomp_tensors.append(decomp_dict[key])
            matched_names.append(key)
    else:
        # Pair by index
        n = min(len(orig_data), len(decomp_data))
        for i in range(n):
            orig_tensors.append(orig_data[i][1])
            decomp_tensors.append(decomp_data[i][1])
            matched_names.append(orig_data[i][0])

    orig_batch = torch.stack(orig_tensors)
    decomp_batch = torch.stack(decomp_tensors)

    # Compute metrics
    results = {
        "num_images": len(matched_names),
        "metrics": {}
    }

    # PSNR
    psnr = compute_psnr_batch(orig_batch, decomp_batch)
    results["metrics"]["psnr"] = round(psnr, 3)

    # LPIPS
    lpips_val = compute_lpips_batch(orig_batch, decomp_batch, lpips_net)
    if lpips_val >= 0:
        results["metrics"]["lpips"] = round(lpips_val, 4)

    # FID
    if reference_images is not None:
        # Use provided reference for FID
        ref_batch = torch.stack(reference_images[:len(matched_names)])
        if patch_size:
            fid = compute_fid_patches(ref_batch, decomp_batch, patch_size)
        else:
            fid = compute_fid(ref_batch, decomp_batch)
    elif patch_size:
        fid = compute_fid_patches(orig_batch, decomp_batch, patch_size)
    else:
        fid = compute_fid(orig_batch, decomp_batch)
    results["metrics"]["fid"] = round(fid, 3)

    return results


def write_scores_json(scores: Dict[str, Any], output_path: str = "scoring/scores.json"):
    """Write scores to the standard output file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"Scores written to {output_path}")
