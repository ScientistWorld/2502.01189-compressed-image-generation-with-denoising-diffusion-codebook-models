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

# Try importing optional packages, fail gracefully
try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    HAS_TORCHMETRICS = True
except ImportError:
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


def compute_fid(real_images: torch.Tensor, fake_images: torch.Tensor) -> float:
    """Compute FID between real and fake image distributions."""
    if not HAS_TORCHMETRICS:
        print("Warning: torchmetrics not installed, computing simplified FID")
        return compute_fid_simple(real_images, fake_images)

    # Normalize from [-1, 1] to [0, 1]
    real_norm = (real_images + 1) / 2
    fake_norm = (fake_images + 1) / 2

    # Convert to uint8
    real_uint8 = (real_norm.clamp(0, 1) * 255).to(torch.uint8)
    fake_uint8 = (fake_norm.clamp(0, 1) * 255).to(torch.uint8)

    fid = FrechetInceptionDistance(feature=2048)
    fid.update(real_uint8, real=True)
    fid.update(fake_uint8, real=False)
    return float(fid.compute().item())


def compute_fid_simple(real_images: torch.Tensor, fake_images: torch.Tensor,
                       feature_dim: int = 128) -> float:
    """
    Simplified FID computation using random projections as feature extractor.
    This is a fallback when proper FID libraries aren't available.
    """
    # Flatten and normalize
    real_flat = real_images.view(real_images.shape[0], -1).float()
    fake_flat = fake_images.view(fake_images.shape[0], -1).float()

    # Simple mean/std comparison
    mu_real = real_flat.mean(dim=0)
    mu_fake = fake_flat.mean(dim=0)
    sigma_real = torch.cov(real_flat.T)
    sigma_fake = torch.cov(fake_flat.T)

    diff = mu_real - mu_fake
    covmean = torch.sqrt(sigma_real @ sigma_fake + 1e-6 * torch.eye(diff.shape[0], device=diff.device))

    fid = torch.norm(diff) ** 2 + torch.trace(sigma_real + sigma_fake - 2 * covmean)
    return float(fid.clamp(min=0).sqrt().item())


def compute_fid_patches(real_images: torch.Tensor, fake_images: torch.Tensor,
                        patch_size: int = 64) -> float:
    """
    Compute FID on image patches (used for Kodak and other small datasets).
    For Kodak24 512x512, uses 64x64 patches as per paper protocol.
    """
    all_real_patches = []
    all_fake_patches = []

    for img in real_images:
        patches = extract_patches(img.unsqueeze(0), patch_size)
        all_real_patches.extend(patches)

    for img in fake_images:
        patches = extract_patches(img.unsqueeze(0), patch_size)
        all_fake_patches.extend(patches)

    real_batch = torch.cat(all_real_patches, dim=0)
    fake_batch = torch.cat(all_fake_patches, dim=0)

    return compute_fid(real_batch, fake_batch)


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
