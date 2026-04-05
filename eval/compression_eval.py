#!/usr/bin/env python3
"""
Main evaluation script for DDCM compression.
Evaluates compressed images against originals and produces scores.json.

Usage:
    python eval/compression_eval.py --experiment <name> [options]
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
from pathlib import Path

# Add the workspace to path
sys.path.insert(0, '/home/user')

from eval.metrics import (
    load_images_from_dir, compute_psnr_batch, compute_lpips_batch,
    compute_fid, compute_fid_patches, compute_bpp_from_config,
    evaluate_compression, write_scores_json
)

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False


def main():
    parser = argparse.ArgumentParser(description='Evaluate DDCM compression results')
    parser.add_argument('--experiment', type=str, required=True,
                        help='Experiment name (kodak24, clic2020, div2k, imagenet)')
    parser.add_argument('--orig_dir', type=str, required=True,
                        help='Directory with original images')
    parser.add_argument('--decomp_dir', type=str, required=True,
                        help='Directory with decompressed images')
    parser.add_argument('--output', type=str, default='scoring/scores.json',
                        help='Output scores file')
    parser.add_argument('--patch_fid', action='store_true',
                        help='Use patch-based FID computation')
    parser.add_argument('--patch_size', type=int, default=64,
                        help='Patch size for patch-based FID')
    parser.add_argument('--dataset', type=str, default='kodak24',
                        help='Dataset name for BPP calculation')
    parser.add_argument('--K', type=int, default=None,
                        help='Codebook size K for BPP calculation')
    parser.add_argument('--T', type=int, default=1000,
                        help='Number of timesteps T for BPP calculation')
    parser.add_argument('--M', type=int, default=1,
                        help='Matching pursuit atoms M for BPP calculation')
    parser.add_argument('--C', type=int, default=0,
                        help='Matching pursuit coefficients C for BPP calculation')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device for computation')

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Lazy load LPIPS
    lpips_net = None
    if HAS_LPIPS:
        try:
            lpips_net = lpips.LPIPS(net='alex').eval().to(device)
        except Exception as e:
            print(f"Warning: Could not load LPIPS network: {e}")
            lpips_net = None

    # Load original images
    print(f"Loading original images from {args.orig_dir}...")
    orig_data = load_images_from_dir(args.orig_dir)
    print(f"  Loaded {len(orig_data)} original images")

    # Load decompressed images
    print(f"Loading decompressed images from {args.decomp_dir}...")
    decomp_data = load_images_from_dir(args.decomp_dir)
    print(f"  Loaded {len(decomp_data)} decompressed images")

    if len(orig_data) == 0 or len(decomp_data) == 0:
        print("Error: No images found")
        sys.exit(1)

    # Match images
    orig_dict = {os.path.basename(p): t for p, t in orig_data}
    decomp_dict = {os.path.basename(p): t for p, t in decomp_data}

    matched_orig = []
    matched_decomp = []

    for key in sorted(set(orig_dict.keys()) & set(decomp_dict.keys())):
        matched_orig.append(orig_dict[key])
        matched_decomp.append(decomp_dict[key])

    if len(matched_orig) == 0:
        print("Error: No matching images found between original and decompressed dirs")
        sys.exit(1)

    orig_batch = torch.stack(matched_orig)
    decomp_batch = torch.stack(matched_decomp)

    if device.type == 'cuda':
        orig_batch = orig_batch.to(device)
        decomp_batch = decomp_batch.to(device)

    # Compute BPP if parameters provided
    bpp = None
    if args.K is not None:
        # Get image dimensions from first image
        _, C, H, W = orig_batch.shape
        if args.dataset == 'kodak24':
            # For Kodak 512x512 patches, use 64x64
            H_patch, W_patch = 64, 64
        elif args.dataset in ('clic2020', 'div2k'):
            # For 512x512, use 128x128 patches
            H_patch, W_patch = 128, 128
        else:
            H_patch, W_patch = H, W

        bpp = compute_bpp_from_config(args.T, args.K, args.M, args.C, H_patch, W_patch)
        print(f"Computed BPP: {bpp:.6f} (K={args.K}, T={args.T}, M={args.M})")

    # Compute metrics
    results = {
        "experiment": args.experiment,
        "num_images": len(matched_orig),
    }

    # PSNR
    psnr = compute_psnr_batch(orig_batch, decomp_batch)
    results["psnr"] = round(psnr, 3)
    print(f"PSNR: {psnr:.3f}")

    # LPIPS
    if lpips_net is not None:
        lpips_val = compute_lpips_batch(orig_batch, decomp_batch, lpips_net)
        results["lpips"] = round(lpips_val, 4)
        print(f"LPIPS: {lpips_val:.4f}")

    # FID
    if args.patch_fid:
        fid = compute_fid_patches(orig_batch, decomp_batch, args.patch_size)
        print(f"FID (patch-based, {args.patch_size}x{args.patch_size}): {fid:.3f}")
    else:
        fid = compute_fid(orig_batch, decomp_batch)
        print(f"FID: {fid:.3f}")
    results["fid"] = round(fid, 3)

    if bpp is not None:
        results["bpp"] = round(bpp, 6)

    # Write scores
    write_scores_json({args.experiment: results}, args.output)
    print(f"\nResults written to {args.output}")

    # Print summary
    print("\n=== Summary ===")
    for k, v in results.items():
        if k != 'num_images':
            print(f"  {k}: {v}")


if __name__ == '__main__':
    main()
