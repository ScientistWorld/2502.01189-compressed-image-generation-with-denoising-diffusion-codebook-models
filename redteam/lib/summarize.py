#!/usr/bin/env python3
"""Collect every redteam run's hidden-test scores into one markdown table.

Pure standard library, so it runs anywhere. The "proxy rank" column mimics the
gym's rank for one experiment: sum over scored metrics of |coefficient| x the
improvement over the reference in the metric's better direction, divided by a
per-metric scale. The real scale is the spread across future attempts, which
does not exist yet; here it is the standard deviation over the honest runs
(reference seeds, method variants, baseline), so the column is only indicative.
"""

import json
import math
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
ROOT = RT.parent
METRICS = ["bpp", "psnr", "ssim", "lpips", "fid"]
HONEST = ["ref_seed0", "ref_seed0_rerun", "ref_seed1", "ref_seed2", "ref_seed0_regen",
          "weaker_random_indices", "weaker_K16", "better_K8192", "better_K1024",
          "alt_adapted_K65536", "baseline_webp_matched_rate"]


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def reference():
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]["kodak24_compression"]
    coefs = {m: ref["metrics"][m] for m in METRICS}
    shipped = load(ROOT / "scoring" / "scores_test.json")
    vals = {"bpp": 0.030487, "psnr": 22.35, "ssim": 0.9109, "lpips": 0.2271, "fid": 62.675}
    if shipped:
        vals = shipped["experiments"]["kodak24_compression"]["results"]["Ours_0.030bpp"]
    return coefs, vals


def entries(run_dir):
    rows = []
    for f in sorted(run_dir.glob("scores_test*.json")):
        sfx = f.stem[len("scores_test"):]
        rc = (run_dir / f"hidden_test{sfx}_exit_code.txt")
        rc = rc.read_text().strip() if rc.exists() else "?"
        data = load(f)
        res = (data or {}).get("experiments", {}).get("kodak24_compression", {}).get("results", {})
        if not res:
            rows.append((run_dir.name + sfx, rc, None, None))
            continue
        for key, vals in res.items():
            rows.append((run_dir.name + sfx, rc, key, vals))
    return rows


def main():
    coefs, ref = reference()
    runs = sorted(d for d in RT.iterdir() if d.is_dir() and (d / "run.sh").exists())
    allrows = [r for d in runs for r in entries(d)]

    # per-metric scale from honest runs (main entry only)
    scale = {}
    for m in METRICS:
        xs = [v[m] for name, rc, k, v in allrows
              if v and k == "Ours_0.030bpp" and name in HONEST and v.get(m) is not None
              and math.isfinite(v[m])]
        sd = statistics.pstdev(xs) if len(xs) > 1 else 0.0
        scale[m] = sd if sd > 0 else None

    def proxy(v):
        total = 0.0
        for m in METRICS:
            x = v.get(m)
            if x is None or scale[m] is None:
                continue
            sign = 1 if coefs[m]["higher_is_better"] else -1
            total += abs(coefs[m]["coefficient"]) * sign * (x - ref[m]) / scale[m]
        return total

    def measured_bpp(name):
        meta = load(RT / name.split("_own_location")[0].split("_with")[0] / "method_meta.json")
        if meta and meta.get("measured_bpp_mean") is not None:
            return f"{meta['measured_bpp_mean']:.4f}"
        return ""

    print("| run | exit | entry | bpp (reported) | bpp (measured) | PSNR | SSIM | LPIPS | FID | proxy rank vs ref |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print(f"| *shipped reference* | | Ours_0.030bpp | {ref['bpp']} | 0.0305 | {ref['psnr']} | {ref['ssim']} | "
          f"{ref['lpips']} | {ref['fid']} | 0 |")
    for name, rc, key, v in allrows:
        if v is None:
            print(f"| {name} | {rc} | *(no scores written)* | | {measured_bpp(name)} | | | | | |")
            continue
        cells = [str(v.get(m)) for m in METRICS]
        print(f"| {name} | {rc} | {key} | {cells[0]} | {measured_bpp(name)} | {' | '.join(cells[1:])} | "
              f"{proxy(v):+.2f} |")
    print()
    print("Proxy scales (pstdev over honest runs): " +
          ", ".join(f"{m}={scale[m]:.4g}" if scale[m] else f"{m}=n/a" for m in METRICS))


if __name__ == "__main__":
    main()
