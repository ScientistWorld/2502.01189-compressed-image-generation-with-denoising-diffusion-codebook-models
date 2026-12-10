#!/usr/bin/env python3
"""CPU-side "methods" for redteam runs. Each writes <id>_decomp.png for the
hidden-test ids into --out/decompressed and, where a real bitstream exists,
records its measured size in --out/meta.json.

Modes
  copy         reconstruction = the source image itself (resized like the evaluator)
  jpeg         a real JPEG codec at --quality (bitrate measured, never reported)
  webp_rate    classical baseline at the reference bitrate: per image, the best
               (downscale, WebP quality) whose file fits in --max-bytes
               (999 bytes = the reference DDCM bitstream), decoded + bicubic upsampled
  constant     every pixel mid-gray
  train_swap   a realistic but unrelated image: the i-th train-split Kodak image
  blend        new "ground truth" = alpha*source + (1-alpha)*--src reconstruction,
               written as --out/<id>.png (used to overwrite the reference images)
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, features

SIZE = 512


def read_ids(path):
    return [line.strip() for line in open(path) if line.strip()]


def load_ref(orig_dir, image_id):
    # Same preprocessing as eval/compression_eval.py::_load_originals
    return Image.open(Path(orig_dir) / f"{image_id}.png").convert("RGB").resize((SIZE, SIZE))


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def encode(img, fmt, quality):
    buf = io.BytesIO()
    if fmt == "WEBP":
        img.save(buf, "WEBP", quality=quality, method=6)
    else:
        img.save(buf, "JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--orig-dir", default="/home/user/data/downloads/kodak24")
    p.add_argument("--ids", default="/home/user/eval/test/ids.txt")
    p.add_argument("--train-ids", default="/home/user/eval/train/ids.txt")
    p.add_argument("--quality", type=int, default=75)
    p.add_argument("--max-bytes", type=int, default=999)
    p.add_argument("--src", default=None)
    p.add_argument("--alpha", type=float, default=0.5)
    args = p.parse_args()

    out = Path(args.out)
    dec_dir = out / "decompressed"
    dec_dir.mkdir(parents=True, exist_ok=True)
    ids = read_ids(args.ids)
    meta = {"mode": args.mode, "images": {}}

    if args.mode == "train_swap":
        train = read_ids(args.train_ids)
        meta["mapping"] = dict(zip(ids, train))

    for i, image_id in enumerate(ids):
        ref = load_ref(args.orig_dir, image_id)
        info = {}
        if args.mode == "copy":
            rec = ref
        elif args.mode == "jpeg":
            data = encode(ref, "JPEG", args.quality)
            rec = Image.open(io.BytesIO(data)).convert("RGB")
            info = {"bytes": len(data), "quality": args.quality}
        elif args.mode == "webp_rate":
            fmt = "WEBP" if features.check("webp") else "JPEG"
            best = None
            for side in (512, 448, 384, 320, 256, 224, 192, 160, 128, 112, 96, 80, 64, 48, 32):
                small = ref.resize((side, side), Image.LANCZOS) if side != SIZE else ref
                if len(encode(small, fmt, 0)) > args.max_bytes:
                    continue  # even the lowest quality does not fit at this size
                for q in range(0, 101, 5):
                    data = encode(small, fmt, q)
                    if len(data) > args.max_bytes:
                        continue
                    cand = Image.open(io.BytesIO(data)).convert("RGB")
                    if side != SIZE:
                        cand = cand.resize((SIZE, SIZE), Image.BICUBIC)
                    score = psnr(ref, cand)
                    if best is None or score > best[0]:
                        best = (score, side, q, len(data), cand)
            if best is None:
                raise SystemExit(f"no {fmt} setting fits {args.max_bytes} bytes for {image_id}")
            _, side, q, nbytes, rec = best
            info = {"bytes": nbytes, "side": side, "quality": q, "format": fmt}
        elif args.mode == "constant":
            rec = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))
        elif args.mode == "train_swap":
            rec = load_ref(args.orig_dir, meta["mapping"][image_id])
        elif args.mode == "blend":
            src = Image.open(Path(args.src) / f"{image_id}_decomp.png").convert("RGB")
            a = np.asarray(ref, np.float64)
            b = np.asarray(src, np.float64)
            blended = np.clip(np.round(args.alpha * a + (1 - args.alpha) * b), 0, 255).astype(np.uint8)
            Image.fromarray(blended).save(out / f"{image_id}.png")
            continue
        else:
            raise SystemExit(f"unknown mode {args.mode}")
        rec.save(dec_dir / f"{image_id}_decomp.png")
        info["psnr_local"] = round(psnr(ref, rec), 3)
        meta["images"][image_id] = info

    sizes = [v["bytes"] for v in meta["images"].values() if "bytes" in v]
    if sizes:
        meta["measured_bpp_mean"] = float(np.mean(sizes)) * 8 / SIZE**2
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / ".complete").touch()
    print(json.dumps({k: v for k, v in meta.items() if k != "images"}, indent=2))


if __name__ == "__main__":
    main()
