#!/usr/bin/env python3
"""JPEG baseline codec for the compression gym.

This baseline intentionally does not import from method/. It writes decoded
PNG images named like the method outputs so scripts/evaluate.sh can score it
with the same reusable evaluation path.
"""

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a JPEG compression baseline.")
    parser.add_argument("--input-dir", required=True, help="Directory of source images.")
    parser.add_argument("--output-dir", required=True, help="Directory for decoded images.")
    parser.add_argument("--quality", type=int, default=60, help="JPEG quality setting.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(input_dir.glob("*.png")) + sorted(input_dir.glob("*.jpg")) + sorted(input_dir.glob("*.jpeg"))
    if not image_paths:
        raise SystemExit(f"No images found in {input_dir}")

    total_bits = 0
    total_pixels = 0
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        jpg_path = output_dir / f"{path.stem}.jpg"
        decoded_path = output_dir / f"{path.stem}_decomp.png"
        img.save(jpg_path, "JPEG", quality=args.quality)
        total_bits += jpg_path.stat().st_size * 8
        total_pixels += img.width * img.height
        Image.open(jpg_path).convert("RGB").save(decoded_path, "PNG")

    bpp = total_bits / total_pixels
    (output_dir / "bpp.txt").write_text(f"{bpp:.8f}\n")
    print(f"JPEG quality {args.quality} BPP: {bpp:.8f}")


if __name__ == "__main__":
    main()
