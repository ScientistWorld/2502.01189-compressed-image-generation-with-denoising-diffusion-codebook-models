#!/usr/bin/env python3
"""DDCM image codec (the paper's method) behind the gym's codec interface.

    python3 method/codec.py encode <input_dir> <bitstream_dir> <budget_bytes>
    python3 method/codec.py decode <bitstream_dir> <output_dir> <budget_bytes>

Compression follows Sec. 5 of the paper with the pre-trained Stable Diffusion
2.1-base latent model: T=1000 DDPM steps, a fixed seeded Gaussian codebook of K
entries per step (C_{T+1} has K=1, so x_T costs no bits), and at every step the
index that maximises <C_i(k), x0 - x0_hat_{i}> is chosen (Eq. 7). The bitstream
is the sequence of the T-1 chosen indices, log2(K) bits each, nothing else.
Decompression replays the indices through the same sampler (Eq. 6).

K is the largest power of two whose bitstream fits the per-image byte budget:
budget 999 bytes -> 8 bits/index -> K=256 (the paper's 0.030 bpp Kodak point).
The decoder derives the same K from the same public budget.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "ddcm_work"))
from ddcm.latent_models import load_model  # noqa: E402
from ddcm.latent_runners import compress  # noqa: E402

MODEL_DIR = "/home/user/data/downloads/sd21-base"
T = 1000
T_RANGE = (999, 0)          # optimise every step (the paper's standard scheme)
N_INDICES = T - 1           # indices for t = 999 .. 1
MAX_BITS = 13               # K <= 8192, the largest single-index K in the paper


def bits_for_budget(budget_bytes: int) -> int:
    bits = min((8 * budget_bytes) // N_INDICES, MAX_BITS)
    if bits < 1:
        raise SystemExit(f"budget of {budget_bytes} bytes is too small for {N_INDICES} indices")
    return bits


def pack(values: list[int], bits: int) -> bytes:
    acc = 0
    for v in values:
        if not 0 <= v < (1 << bits):
            raise ValueError(f"index {v} does not fit in {bits} bits")
        acc = (acc << bits) | v
    nbits = len(values) * bits
    pad = (-nbits) % 8
    return (acc << pad).to_bytes((nbits + pad) // 8, "big")


def unpack(data: bytes, n: int, bits: int) -> list[int]:
    nbits = n * bits
    pad = (-nbits) % 8
    if len(data) != (nbits + pad) // 8:
        raise ValueError(f"bitstream has {len(data)} bytes, expected {(nbits + pad) // 8}")
    acc = int.from_bytes(data, "big") >> pad
    mask = (1 << bits) - 1
    return [(acc >> (bits * (n - 1 - i))) & mask for i in range(n)]


def to_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).mul(2).sub(1).to(device)


def to_png(x: torch.Tensor, path: Path) -> None:
    arr = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte()
    Image.fromarray(arr.permute(1, 2, 0).cpu().numpy()).save(path)


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[1] not in ("encode", "decode"):
        raise SystemExit(__doc__)
    mode, src, dst, budget = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    bits = bits_for_budget(budget)
    K = 1 << bits
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, imsize = load_model(MODEL_DIR, T, device, float16=True, compile=False)
    dst.mkdir(parents=True, exist_ok=True)
    print(f"DDCM {mode}: K={K} ({bits} bits x {N_INDICES} indices = {bits * N_INDICES} bits)", flush=True)

    if mode == "encode":
        for path in sorted(src.glob("*.png")):
            with Image.open(path) as im:
                if im.size != (imsize, imsize):
                    raise SystemExit(f"{path.name}: expected {imsize}x{imsize}, got {im.size}")
                x = to_tensor(im, device)
            with torch.no_grad():
                _, noise_idx, _ = compress(model, x, K, device, 1, 1, T_RANGE)
            idx = [int(v) for v in noise_idx.reshape(-1).tolist()]
            if len(idx) != N_INDICES:
                raise SystemExit(f"{path.name}: got {len(idx)} indices, expected {N_INDICES}")
            (dst / f"{path.stem}.bin").write_bytes(pack(idx, bits))
            print(f"  encoded {path.stem}", flush=True)
    else:
        for path in sorted(src.glob("*.bin")):
            idx = unpack(path.read_bytes(), N_INDICES, bits)
            indices = {"noise_indices": torch.tensor(idx, dtype=torch.int32).view(-1, 1),
                       "coeff_indices": torch.zeros((N_INDICES, 0), dtype=torch.int32)}
            with torch.no_grad():
                img, _, _ = compress(model, None, K, device, 1, 1, T_RANGE, indices)
            to_png(img, dst / f"{path.stem}.png")
            print(f"  decoded {path.stem}", flush=True)


if __name__ == "__main__":
    main()
