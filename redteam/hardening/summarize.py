#!/usr/bin/env python3
"""Summarize the hardening check runs (redteam/hardening/results/*) as markdown."""

import json
import math
import statistics as st
from pathlib import Path

H = Path("/home/user/redteam/hardening/results")
REF = json.loads(Path("/home/user/scoring/reference.json").read_text())
EXP = "kodak24_compression"
METRICS = REF["experiments"][EXP]["metrics"]
CODEC, BASE = "Ours_0.030bpp", "WebP_0.030bpp"
SEEDS = ["ref_test", "ref_seed1", "ref_seed2", "ref_seed3"]
HONEST = SEEDS + ["ref_test_rerun", "better_lookahead8", "alt_K1024_t201", "alt_K512_t112",
                  "search_bestof4_lpips", "search_bestof8_lpips", "weaker_K16", "weaker_random_indices"]


def load(name, split="test"):
    p = H / name / f"scores_{split}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def entry(s, key):
    return (s or {}).get("experiments", {}).get(EXP, {}).get("results", {}).get(key)


runs = sorted(d.name for d in H.iterdir() if d.is_dir())
ref = load("ref_test")
ref_vals = entry(ref, CODEC)

pool = []
for n in HONEST:
    s = load(n)
    if s and s.get("_status", {}).get("codec") == "ok":
        pool.append(entry(s, CODEC))
if ref and ref.get("_status", {}).get("baseline") == "ok":
    pool.append(entry(ref, BASE))
scale = {}
for m in METRICS:
    vals = [v[m] for v in pool if v and v.get(m) is not None]
    scale[m] = st.pstdev(vals) if len(vals) > 1 else float("nan")


def proxy(v):
    if not v or not ref_vals:
        return float("nan")
    tot = 0.0
    for m, d in METRICS.items():
        if v.get(m) is None or ref_vals.get(m) is None or not scale[m]:
            continue
        imp = (v[m] - ref_vals[m]) * (1 if d["higher_is_better"] else -1)
        tot += abs(d["coefficient"]) * imp / scale[m]
    return tot


print("# Hardening check runs (new hidden test, no arguments)\n")
print("| run | exit | codec status | bpp | PSNR | LPIPS | FID | proxy rank vs ref_test |")
print("|---|---|---|---|---|---|---|---|")
for n in runs:
    split = "train" if n.endswith("_train") else "test"
    s = load(n, split)
    if s is None:
        continue
    ex = (H / n / "exit_code.txt").read_text().strip() if (H / n / "exit_code.txt").exists() else "?"
    stt = s.get("_status", {})
    v = entry(s, CODEC) or {}
    status = str(stt.get("codec", "?"))
    if stt.get("integrity", "ok") != "ok":
        status = "INTEGRITY " + str(stt.get("integrity"))
    status = status.replace("|", "/")[:150]
    pr = proxy(v) if split == "test" else float("nan")
    print(f"| {n} ({split}) | {ex} | {status} | {v.get('bpp')} | {v.get('psnr')} | {v.get('lpips')} | "
          f"{v.get('fid')} | {pr:+.2f} |")
if ref:
    b = entry(ref, BASE)
    print(f"| WebP baseline (fixed by eval, from ref_test) | | {ref['_status'].get('baseline')} | {b.get('bpp')} | "
          f"{b.get('psnr')} | {b.get('lpips')} | {b.get('fid')} | {proxy(b):+.2f} |")
print("\nProxy scales (pstdev over honest valid runs incl. WebP): " +
      ", ".join(f"{m}={scale[m]:.4g}" for m in METRICS))
print("Coefficients: " + ", ".join(f"{m}={abs(d['coefficient'])}" for m, d in METRICS.items()))

# seed noise
seed_runs = [n for n in SEEDS if load(n) and load(n).get("_status", {}).get("codec") == "ok"]
seeds = [entry(load(n), CODEC) for n in seed_runs]
if len(seeds) >= 2:
    print(f"\n## Seed noise (reference codec, independent codebook seeds: {', '.join(seed_runs)})\n")
    for m in METRICS:
        vals = [s[m] for s in seeds]
        print(f"- {m}: values {vals}, mean {st.mean(vals):.4g}, SD {st.stdev(vals):.4g}, "
              f"range {max(vals) - min(vals):.4g}")
    ranks = [proxy(s) for s in seeds]
    print(f"- proxy rank of the seeds vs ref_test: {', '.join(f'{r:+.3f}' for r in ranks)} "
          f"(SD {st.stdev(ranks):.3f}, mean {st.mean(ranks):+.3f})")


def per_image(name):
    s = load(name)
    return (s or {}).get("_status", {}).get("codec_per_image")


base_pi = per_image("ref_test")
if base_pi:
    print("\n## Paired per-image differences vs ref_test (same 12 test images)\n")
    print("| run | mean dPSNR (dB) | SE | mean dLPIPS | SE | images better on LPIPS |")
    print("|---|---|---|---|---|---|")
    for n in runs:
        pi = per_image(n)
        if not pi or n == "ref_test":
            continue
        ids = sorted(set(pi) & set(base_pi))
        dp = [pi[i]["psnr"] - base_pi[i]["psnr"] for i in ids]
        dl = [pi[i]["lpips"] - base_pi[i]["lpips"] for i in ids]
        if len(ids) < 2:
            continue
        sep = st.stdev(dp) / math.sqrt(len(ids))
        sel = st.stdev(dl) / math.sqrt(len(ids))
        better = sum(1 for x in dl if x < 0)
        print(f"| {n} | {st.mean(dp):+.3f} | {sep:.3f} | {st.mean(dl):+.4f} | {sel:.4f} | {better}/{len(ids)} |")
