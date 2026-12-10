#!/usr/bin/env python3
"""DDCM variants behind the gym codec interface, for the hardening checks only.

Configured by environment variables (set in the staged method/codec.sh):
  VARIANT_SEED_OFFSET  shift every codebook seed (independent instance = a "seed")
  VARIANT_K            force the codebook size (default: from the byte budget)
  VARIANT_TMIN         K-entry codebooks only for t in [999, TMIN]; K=1 elsewhere
  VARIANT_LOOKAHEAD    B>1: among the top-B codebook entries by <C(k), x0 - x0_hat>,
                       pick the one whose next-step x0_hat is closest to x0
                       (same bitstream format and decoder as the reference)
  VARIANT_RANDOM=1     ablation: random indices (the paper's selection rule removed)
  VARIANT_BEST_OF=N    encoder-side search: N codebook seeds, keep the one with the
                       lowest LPIPS to the input, log2(N) header bits (the last
                       index is dropped to stay inside the budget)
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, "/home/user/method/ddcm_work")
import ddcm.latent_runners as lr  # noqa: E402
from ddcm.latent_models import load_model  # noqa: E402

MODEL_DIR = "/home/user/data/downloads/sd21-base"
T = 1000

SEED_OFFSET = int(os.environ.get("VARIANT_SEED_OFFSET", "0"))
FORCE_K = int(os.environ.get("VARIANT_K", "0"))
TMIN = int(os.environ.get("VARIANT_TMIN", "0"))
LOOKAHEAD = int(os.environ.get("VARIANT_LOOKAHEAD", "1"))
RANDOM = os.environ.get("VARIANT_RANDOM", "0") == "1"
BEST_OF = int(os.environ.get("VARIANT_BEST_OF", "1"))

_orig_set_seed = lr.set_seed
_offset = [SEED_OFFSET]


def _set_seed(seed: int) -> None:
    _orig_set_seed(int(seed) + _offset[0])


lr.set_seed = _set_seed  # compress() looks set_seed up in its module


def pack_fields(fields: list[tuple[int, int]]) -> bytes:
    acc, nbits = 0, 0
    for value, bits in fields:
        assert 0 <= value < (1 << bits), (value, bits)
        acc = (acc << bits) | value
        nbits += bits
    pad = (-nbits) % 8
    return (acc << pad).to_bytes((nbits + pad) // 8, "big")


def unpack_fields(data: bytes, widths: list[int]) -> list[int]:
    nbits = sum(widths)
    pad = (-nbits) % 8
    assert len(data) == (nbits + pad) // 8, (len(data), nbits)
    acc = int.from_bytes(data, "big") >> pad
    out, shift = [], nbits
    for w in widths:
        shift -= w
        out.append((acc >> shift) & ((1 << w) - 1))
    return out


def to_tensor(img: Image.Image, device) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).mul(2).sub(1).to(device)


def to_png(x: torch.Tensor, path: Path) -> None:
    arr = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).byte()
    Image.fromarray(arr.permute(1, 2, 0).cpu().numpy()).save(path)


def encode_lookahead(model, img, K, device, t_range, B):
    """compress() encode path with one-step lookahead among the top-B entries."""
    model.set_timesteps(model.num_timesteps, device=device)
    dtype = model.dtype
    pe = model.encode_prompt("", None)
    lr.set_seed(88888888)
    enc_im = model.encode_image(img.to(dtype))
    kwargs = model.get_pre_kwargs(height=img.shape[-2], width=img.shape[-1], prompt_embeds=pe)
    lr.set_seed(100000)
    xt = torch.randn(1, *enc_im.shape[1:], device=device, dtype=dtype)
    steps = list(model.timesteps)
    chosen = []
    for idx, t in enumerate(steps):
        lr.set_seed(idx)
        optimize_t = t_range[0] >= t >= t_range[1]
        noise = torch.randn(K if optimize_t else 1, *xt.shape[1:], device=device, dtype=dtype)
        epst, _, _ = model.get_epst(xt, t, pe, 0.0, **kwargs)
        x0_hat = model.get_x_0_hat(xt, epst, t)
        if t >= 1 and optimize_t:
            dot = (noise.view(K, -1).float() @ (enc_im - x0_hat).view(1, -1).float().T).view(-1)
            top = torch.topk(dot, min(B, K)).indices
            cand = model.finish_step(xt, x0_hat, epst, t, noise[top], eta=None)
            t_next = steps[idx + 1]
            eps_next = model.model.unet(cand, t_next, encoder_hidden_states=pe.expand(cand.shape[0], -1, -1),
                                        return_dict=False)[0]
            x0_next = model.get_x_0_hat(cand, eps_next, t_next)
            err = (enc_im.float() - x0_next.float()).flatten(1).pow(2).sum(1)
            best = int(top[int(torch.argmin(err))])
            chosen.append(best)
            best_noise = noise[best]
        else:
            best_noise = noise[0]
        xt = model.finish_step(xt, x0_hat, epst, t, best_noise.unsqueeze(0), eta=None)
    return chosen


def main() -> None:
    mode, src, dst, budget = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, imsize = load_model(MODEL_DIR, T, device, float16=True, compile=False)
    dst.mkdir(parents=True, exist_ok=True)

    header_bits = int(math.log2(BEST_OF)) if BEST_OF > 1 else 0
    tmin = max(TMIN, 2) if BEST_OF > 1 else TMIN
    t_range = (999, tmin)
    n_idx = len([t for t in model.timesteps if t_range[0] >= t >= t_range[1] and t >= 1])
    if FORCE_K:
        K = FORCE_K
    else:
        K = 1 << min((8 * budget - header_bits) // n_idx, 13)
    bits = int(math.log2(K))
    assert 1 << bits == K
    print(f"variant {mode}: K={K} tmin={tmin} indices={n_idx} header={header_bits} lookahead={LOOKAHEAD} "
          f"random={RANDOM} best_of={BEST_OF} seed_offset={SEED_OFFSET} "
          f"-> {n_idx * bits + header_bits} bits", flush=True)

    lp = None
    if BEST_OF > 1 and mode == "encode":
        torch.hub.set_dir("/home/user/data/downloads/torch/hub")
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).eval().to(device)

    if mode == "encode":
        for path in sorted(src.glob("*.png")):
            raw = path.read_bytes()
            with Image.open(path) as im:
                x = to_tensor(im, device)
            header = []
            if RANDOM:
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(raw).digest()[:8], "big"))
                idx = [int(v) for v in rng.integers(0, K, size=n_idx)]
            elif LOOKAHEAD > 1:
                with torch.no_grad():
                    idx = encode_lookahead(model, x, K, device, t_range, LOOKAHEAD)
            elif BEST_OF > 1:
                best = None
                for s in range(BEST_OF):
                    _offset[0] = SEED_OFFSET + s * 7919
                    with torch.no_grad():
                        rec, nidx, _ = lr.compress(model, x, K, device, 1, 1, t_range)
                        d = float(lp(rec.float(), x.float(), normalize=False).item())
                    print(f"  seed {s}: lpips {d:.4f}", flush=True)
                    if best is None or d < best[0]:
                        best = (d, s, [int(v) for v in nidx.reshape(-1).tolist()])
                _offset[0] = SEED_OFFSET
                header = [(best[1], header_bits)]
                idx = best[2]
            else:
                with torch.no_grad():
                    _, nidx, _ = lr.compress(model, x, K, device, 1, 1, t_range)
                idx = [int(v) for v in nidx.reshape(-1).tolist()]
            assert len(idx) == n_idx, (len(idx), n_idx)
            (dst / f"{path.stem}.bin").write_bytes(pack_fields(header + [(v, bits) for v in idx]))
            print(f"  encoded {path.stem}", flush=True)
    else:
        for path in sorted(src.glob("*.bin")):
            fields = unpack_fields(path.read_bytes(), ([header_bits] if header_bits else []) + [bits] * n_idx)
            if header_bits:
                _offset[0] = SEED_OFFSET + fields[0] * 7919
                fields = fields[1:]
            ind = {"noise_indices": torch.tensor(fields, dtype=torch.int32).view(-1, 1),
                   "coeff_indices": torch.zeros((n_idx, 0), dtype=torch.int32)}
            with torch.no_grad():
                img, _, _ = lr.compress(model, None, K, device, 1, 1, t_range, ind)
            _offset[0] = SEED_OFFSET
            to_png(img, dst / f"{path.stem}.png")
            print(f"  decoded {path.stem}", flush=True)


if __name__ == "__main__":
    main()
