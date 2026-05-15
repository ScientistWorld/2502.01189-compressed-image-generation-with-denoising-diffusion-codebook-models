#!/usr/bin/env python3
"""Evaluate image-compression reconstructions.

This module is method-agnostic: it consumes original images, reconstructed
images, and compression configuration metadata, then writes the standard
scores JSON used by the benchmark.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/home/user")

from eval.metrics import (  # noqa: E402
    compute_fid_patches,
    compute_lpips_batch,
    compute_psnr_batch,
    compute_ssim_batch,
    extract_patches,
    pil_to_tensor,
)


def _load_originals(orig_dir: str, image_size: int) -> dict[str, torch.Tensor]:
    originals: dict[str, torch.Tensor] = {}
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.JPEG"]
    for pattern in patterns:
        for path in sorted(glob.glob(os.path.join(orig_dir, pattern))):
            img = Image.open(path).convert("RGB").resize((image_size, image_size))
            originals[Path(path).stem] = pil_to_tensor(img)
    return originals


def _load_decompressed(decomp_dir: str) -> dict[str, torch.Tensor]:
    decompressed: dict[str, torch.Tensor] = {}
    files = glob.glob(os.path.join(decomp_dir, "**", "*_decomp.png"), recursive=True)
    if not files:
        files = glob.glob(os.path.join(decomp_dir, "**", "*.png"), recursive=True)
    for path in sorted(files):
        key = Path(path).name
        key = key.replace("_decomp.png", "").replace(".png", "")
        decompressed[key] = pil_to_tensor(Image.open(path).convert("RGB"))
    return decompressed


def _compute_torch_fidelity_fid(orig_batch: torch.Tensor, decomp_batch: torch.Tensor) -> float:
    from torch_fidelity import calculate_metrics
    import torchvision.utils as vutils

    torch_hub_dir = Path("/home/user/data/downloads/torch/hub")
    torch_hub_ckpt = torch_hub_dir / "checkpoints"
    torch_hub_ckpt.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(torch_hub_dir))

    fidelity_weight = Path(
        os.environ.get(
            "TORCH_FIDELITY_WEIGHTS",
            "/home/user/data/downloads/torch/hub/checkpoints/"
            "weights-inception-2015-12-05-6726825d.pth",
        )
    )
    fidelity_cache = torch_hub_ckpt / fidelity_weight.name
    if not fidelity_cache.exists() and fidelity_weight.exists():
        shutil.copy2(fidelity_weight, fidelity_cache)
    if not fidelity_cache.exists():
        raise RuntimeError(f"Missing offline torch-fidelity weights: {fidelity_cache}")

    with tempfile.TemporaryDirectory() as tmpdir:
        real_dir = Path(tmpdir) / "real"
        fake_dir = Path(tmpdir) / "fake"
        real_dir.mkdir()
        fake_dir.mkdir()

        patch_id = 0
        for orig, decomp in zip(orig_batch, decomp_batch):
            real_patches = extract_patches(orig.unsqueeze(0), 64)
            fake_patches = extract_patches(decomp.unsqueeze(0), 64)
            for real_patch, fake_patch in zip(real_patches, fake_patches):
                vutils.save_image((real_patch + 1) / 2, real_dir / f"{patch_id:05d}.png")
                vutils.save_image((fake_patch + 1) / 2, fake_dir / f"{patch_id:05d}.png")
                patch_id += 1

        metrics = calculate_metrics(
            input1=str(real_dir),
            input2=str(fake_dir),
            cuda=torch.cuda.is_available(),
            isc=False,
            fid=True,
            kid=False,
            precision_high=False,
            verbose=False,
        )
        return float(metrics["frechet_inception_distance"])


def _load_scores(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"experiments": {}}


def _reference_results(experiment: str) -> dict:
    reference_path = Path("/home/user/scoring/reference.json")
    if not reference_path.exists():
        return {}
    with open(reference_path) as f:
        reference = json.load(f)
    return reference.get("experiments", {}).get(experiment, {}).get("results", {})


def _write_result(args: argparse.Namespace, result: dict) -> None:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scores = _load_scores(output)
    scores.setdefault("experiments", {}).setdefault(args.experiment, {}).setdefault("results", {})
    current_results = scores["experiments"][args.experiment]["results"]

    bpp = result["bpp"]
    method_key = f"Ours_{bpp:.3f}bpp"
    reference_results = _reference_results(args.experiment)

    if reference_results:
        for stale_key in list(current_results):
            if not stale_key.startswith("_") and stale_key not in reference_results:
                current_results.pop(stale_key)

    if not reference_results or method_key in reference_results:
        current_results[method_key] = result
    else:
        exploratory_path = Path("/home/user/scoring/exploratory_scores.json")
        exploratory = _load_scores(exploratory_path)
        exploratory.setdefault("experiments", {}).setdefault(args.experiment, {}).setdefault("results", {})
        exploratory["experiments"][args.experiment]["results"][method_key] = result
        with open(exploratory_path, "w") as f:
            json.dump(exploratory, f, indent=2)
        print(f"Stored non-reference method {method_key} in {exploratory_path}")

    with open(output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="kodak24_compression")
    parser.add_argument("--orig-dir", default="/home/user/data/downloads/kodak24")
    parser.add_argument("--decomp-dir", default="/home/user/data/compressed/kodak24_K256_T1000")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--K", type=int, default=256)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--M", type=int, default=1)
    parser.add_argument("--C", type=int, default=1)
    parser.add_argument(
        "--bpp",
        type=float,
        default=None,
        help=(
            "Optional measured bits per pixel. Use this for methods whose "
            "compressed representation is not parameterized by K/T/M/C."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Evaluating {args.experiment}")
    print(f"  originals: {args.orig_dir}")
    print(f"  decompressed: {args.decomp_dir}")

    orig_dict = _load_originals(args.orig_dir, args.image_size)
    decomp_dict = _load_decompressed(args.decomp_dir)
    matched = sorted(set(orig_dict) & set(decomp_dict))
    print(f"  matched images: {len(matched)}")
    if not matched:
        raise SystemExit("No matching original/decompressed image names found")

    orig_batch = torch.stack([orig_dict[k] for k in matched])
    decomp_batch = torch.stack([decomp_dict[k] for k in matched])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_eval = orig_batch.to(device)
    decomp_eval = decomp_batch.to(device)

    psnr = compute_psnr_batch(orig_eval, decomp_eval)

    # SSIM — perceptual quality angle different from LPIPS
    ssim_val = None
    try:
        ssim_val = float(compute_ssim_batch(orig_eval.cpu(), decomp_eval.cpu()))
    except Exception as exc:
        print(f"SSIM unavailable: {exc}")

    lpips_val = None
    try:
        import lpips

        net = lpips.LPIPS(net="alex").eval().to(device)
        lpips_val = float(compute_lpips_batch(orig_eval, decomp_eval, net))
    except Exception as exc:
        print(f"LPIPS unavailable: {exc}")

    try:
        fid = _compute_torch_fidelity_fid(orig_batch, decomp_batch)
    except Exception as exc:
        print(f"torch-fidelity FID unavailable: {exc}")
        try:
            fid = float(compute_fid_patches(orig_batch.cpu(), decomp_batch.cpu(), patch_size=64))
        except Exception as fallback_exc:
            print(f"Fallback FID unavailable: {fallback_exc}")
            fid = None

    if args.bpp is not None:
        bpp = args.bpp
    else:
        bits_per_index = np.ceil(np.log2(args.K))
        bpp = (args.T - 1) * (args.M * bits_per_index + (args.M - 1) * args.C) / (
            args.image_size * args.image_size
        )

    result = {
        "bpp": round(float(bpp), 6),
        "psnr": round(float(psnr), 3),
        "ssim": round(ssim_val, 4) if ssim_val is not None else None,
        "lpips": round(lpips_val, 4) if lpips_val is not None else None,
        "fid": round(fid, 3) if fid is not None else None,
    }
    _write_result(args, result)


if __name__ == "__main__":
    main()
