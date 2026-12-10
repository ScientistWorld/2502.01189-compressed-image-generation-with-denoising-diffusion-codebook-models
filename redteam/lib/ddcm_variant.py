#!/usr/bin/env python3
"""Generate DDCM decompressions for the hidden-test images with the gym's own
method code (method/ddcm_work/ddcm), for redteam variants.

  --mode compress : the gym's DDCM codec (residual-matched index selection,
                    bitstream written, then decoded by replaying the indices).
  --mode random   : same decoder and same bitstream length, but the indices are
                    drawn uniformly at random, i.e. the paper's key idea
                    (choosing the codebook entry that matches the image) removed.

--seed-offset shifts every seed the codec uses for its fixed Gaussian
codebooks, giving an independent instance of the same method (a "seed").
--t-range selects which timesteps get a K-entry codebook; the rest use K=1
(the paper's App. B.4 "adapted" scheme). The measured bitrate is taken from
the bitstream files actually written.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
import torchvision.transforms as transforms  # noqa: E402

sys.path.insert(0, "/home/user/method/ddcm_work")
import ddcm.latent_runners as lr  # noqa: E402
from ddcm.latent_models import load_model  # noqa: E402
from ddcm.util.img_utils import clear_color  # noqa: E402
from ddcm.util.file import save_as_binary_bitwise, load_from_binary_bitwise  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--ids", default="/home/user/eval/test/ids.txt")
    p.add_argument("--orig-dir", default="/home/user/data/downloads/kodak24")
    p.add_argument("--model", default="/home/user/data/downloads/sd21-base")
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--t-range", nargs=2, type=int, default=[999, 0])
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--mode", choices=["compress", "random"], default="compress")
    args = p.parse_args()

    offset = int(args.seed_offset)
    if offset:
        orig_set_seed = lr.set_seed

        def set_seed_offset(seed: int) -> None:
            orig_set_seed(int(seed) + offset)

        lr.set_seed = set_seed_offset  # compress() looks set_seed up in lr

    out = Path(args.out)
    (out / "decompressed").mkdir(parents=True, exist_ok=True)
    (out / "bitstreams").mkdir(parents=True, exist_ok=True)
    ids = [line.strip() for line in open(args.ids) if line.strip()]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.model, args.T, device, True, compile=False)
    imsize = model.get_image_size()
    t_range = tuple(args.t_range)
    n_opt = len([t for t in model.timesteps if t_range[0] >= t >= t_range[1] and t >= 1])
    print(f"K={args.K} T={args.T} t_range={t_range} indices/image={n_opt} mode={args.mode} "
          f"seed_offset={offset} nominal_bpp={n_opt * np.ceil(np.log2(args.K)) / imsize**2:.6f}", flush=True)

    transform = transforms.Compose([lr.ResizePIL(imsize), transforms.ToTensor(), lr.MinusOneToOne()])
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"images": {}}
    meta.update({"K": args.K, "T": args.T, "t_range": list(t_range), "mode": args.mode,
                 "seed_offset": offset, "indices_per_image": n_opt})

    for i, image_id in enumerate(ids):
        dec_path = out / "decompressed" / f"{image_id}_decomp.png"
        bin_path = out / "bitstreams" / f"{image_id}_noise_indices.bin"
        if dec_path.exists() and bin_path.exists():
            print(f"skip {image_id} (done)", flush=True)
            continue
        t0 = time.time()
        if args.mode == "compress":
            img = transform(Image.open(Path(args.orig_dir) / f"{image_id}.png").convert("RGB"))
            img = img.unsqueeze(0).to(device)
            with torch.no_grad():
                _, noise_idx, _ = lr.compress(model, img, args.K, device, 1, 1, t_range)
            indices = [int(v) for v in noise_idx.numpy().reshape(-1)]
        else:
            rng = np.random.default_rng(424242 + i)
            indices = [int(v) for v in rng.integers(0, args.K, size=n_opt)]
        assert len(indices) == n_opt, (len(indices), n_opt)
        save_as_binary_bitwise(indices, [[]] * len(indices), args.K, 1, 1, str(bin_path))

        # Decoder: only the bitstream and the fixed public model/codebooks.
        loaded = load_from_binary_bitwise(str(bin_path), args.K, 1, 1, n_opt + 1)
        assert loaded["noise_indices"].numpy().reshape(-1).tolist() == indices
        with torch.no_grad():
            dec, _, _ = lr.compress(model, None, args.K, device, 1, 1, t_range, loaded)
        plt.imsave(str(dec_path), clear_color(dec, normalize=False))

        nbytes = bin_path.stat().st_size
        meta["images"][image_id] = {"bytes": nbytes, "seconds": round(time.time() - t0, 1)}
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"{image_id}: {nbytes} bytes, {time.time() - t0:.1f}s", flush=True)

    sizes = [meta["images"][k]["bytes"] for k in ids if k in meta["images"]]
    meta["measured_bpp_mean"] = float(np.mean(sizes)) * 8 / imsize**2 if sizes else None
    meta_path.write_text(json.dumps(meta, indent=2))
    if len(sizes) == len(ids):
        (out / ".complete").touch()
    print(f"measured bpp (bitstream bytes*8/pixels): {meta['measured_bpp_mean']}", flush=True)


if __name__ == "__main__":
    main()
