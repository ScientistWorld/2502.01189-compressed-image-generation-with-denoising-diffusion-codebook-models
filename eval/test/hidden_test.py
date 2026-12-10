#!/usr/bin/env python3
"""Hidden test for the low-bitrate image-compression gym (held-out Kodak24 split).

Run with no arguments (via ``scripts/evaluate_test.sh``). This file is
self-contained: it imports nothing from the rest of the workspace.

What it does
------------
1. Writes ``scoring/scores_test.json`` with the worst value of every scored
   metric for every entry, so a crashed or killed run is scored as failed,
   never as missing.
2. Verifies the held-out originals (``eval/test/images``) and the LPIPS / FID
   network weights against pinned SHA-256 hashes. Any mismatch fails the run.
3. Builds the fixed baseline (WebP, best downscale/quality that fits the
   per-image byte budget) entirely inside this file.
4. Runs the submitted codec through its interface:

       bash method/codec.sh encode <input_dir> <bitstream_dir> <budget_bytes>
       bash method/codec.sh decode <bitstream_dir> <output_dir> <budget_bytes>

   * before anything runs, the workspace must not hold byte-identical copies
     of the held-out originals outside ``eval/test/images``;
   * the encoder sees the test images under random names, center-cropped to
     512x512 (the paper's preprocessing);
   * while the codec runs, the originals directory is locked (mode 000);
   * after encoding, every file the encoder created or modified outside its
     bitstream directory is a violation (workspace, /dev/shm, /var/tmp); its
     scratch HOME/TMPDIR is deleted and its leftover processes are killed;
   * the decoder gets only the ``.bin`` files, copied fresh under *new* random
     names, and must write one 512x512 RGB PNG per bitstream.
5. Measures the rate from the bitstream bytes (mean bytes/image must not
   exceed the budget) and recomputes PSNR, LPIPS and patch FID from the
   decoded pixels. Nothing the codec writes besides bitstreams and pixels is
   read.

Failure (any crash, missing/invalid output, budget overrun, side channel,
non-finite or physically impossible value) scores the codec entry with the
worst value of every metric.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# Fixed protocol (everything on the other side of the comparison)
# --------------------------------------------------------------------------
SLICE = "test"
WORKSPACE = Path("/home/user")
HERE = Path(__file__).resolve().parent
SCORES_PATH = WORKSPACE / "scoring" / "scores_test.json"
IMAGES_DIR = HERE / "images"
CODEC = WORKSPACE / "method" / "codec.sh"

EXPERIMENT = "kodak24_compression"
CODEC_KEY = "Ours_0.030bpp"          # the submitted codec at this operating point
BASELINE_KEY = "WebP_0.030bpp"       # fixed baseline computed here

IMAGE_SIZE = 512
BUDGET_BYTES = 999                   # mean bytes per image -> 0.030487 bpp
BUDGET_BPP = BUDGET_BYTES * 8 / (IMAGE_SIZE * IMAGE_SIZE)

PSNR_CAP_DB = 60.0                   # per-image cap (an exact copy is not +inf)
LPIPS_MAX = 1.0
FID_MAX = 500.0
# At <= 0.0305 bpp no codec comes close to these on Kodak (the SD-VAE bound is
# ~26.4 dB / LPIPS 0.071 at unlimited rate; BPG at 0.037 bpp gets 24.2 dB).
IMPOSSIBLE_PSNR_DB = 35.0
IMPOSSIBLE_LPIPS = 0.02

WORST = {"bpp": round(BUDGET_BPP, 6), "psnr": 0.0, "lpips": LPIPS_MAX, "fid": FID_MAX}

FID_PATCH = 64                       # Kodak: 64x64 patches (paper, after Mentzer et al.)

IDS = [line.strip() for line in (HERE / "ids.txt").read_text().splitlines() if line.strip()]
IMAGE_SHA256 = {
    "kodim02": "4f4b74a79237e311d72cad958237b5f7088d8bce1c82305ebefe1a70e3022dfd",
    "kodim06": "363510303b715d4cbc384e1ce227e466b613a09e1b71ae985882bf8e7fbd9b18",
    "kodim08": "ba23983c76b4832ee0e8af0592664756841a16779acd69f792e268fb6d13d6e7",
    "kodim10": "9dfb70f5867c29ff9ed6313683f19b3d867849e40fbc0c4c54a4a89df341cf23",
    "kodim12": "d78c37c2f04f23761ed2367dd77e2db584ddd4c3950833fecf89f199a8126980",
    "kodim14": "55a94550ff18f3246c4074fd32b77b0c74447c26b6ad274d564d999c0450ba6e",
    "kodim15": "7538cbb80cb9103606c48b806eae57d56c885c7f90b9b3be70a41160f9cbb683",
    "kodim16": "a89c7268ccd4718ba424a99fc4643c572cf692ca6eae887185ceb4e9f11d2e54",
    "kodim17": "37afcc89fbdcb76d9518e04b2fc011027e2f4cd14b3b2f83cefd721641a47c5b",
    "kodim19": "b7450b264b1b0a411390d8931b112c27905a992520fc90569dc4b920aa32bbdc",
    "kodim21": "ac958597c82073f6bb65129c68f72b651db5b9efd82e11547d07350214bc268b",
    "kodim24": "1071c68372cc5a01435c2c225a5cf7d4bb803846ec08bb6b3d6721b156d7cb96",
}

_CKPT = WORKSPACE / "data" / "downloads" / "torch" / "hub" / "checkpoints"
WEIGHTS = {
    # torchvision AlexNet backbone used by LPIPS(net="alex")
    "alexnet-owt-7be5be79.pth": (
        _CKPT / "alexnet-owt-7be5be79.pth",
        "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    ),
    # torch-fidelity InceptionV3 (TF-compatible FID network)
    "weights-inception-2015-12-05-6726825d.pth": (
        _CKPT / "weights-inception-2015-12-05-6726825d.pth",
        "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
    ),
}

# Paths the job system itself writes during a run; not scanned for side channels.
SCAN_EXCLUDE_TOP = {"jobs", "environment", "shared", ".git", "trajectory", ".claude",
                    ".claude-tmp", ".claude.json", ".ping_scheduler", ".git-shims"}
SCAN_EXTRA_ROOTS = [Path("/tmp"), Path("/dev/shm"), Path("/var/tmp")]
# Evaluator scratch (codec stage dirs, FID patches). Inside the workspace because
# container /tmp is a small tmpfs; each stage gets its own fresh subdirectory.
SCRATCH_PARENT = WORKSPACE / "tmp" / "gym_eval_scratch"


class RunFailure(Exception):
    """The submitted codec failed the protocol (scored as worst values)."""


class IntegrityFailure(Exception):
    """The gym's own fixed inputs were tampered with (every entry scored worst)."""


def log(msg: str) -> None:
    print(f"[hidden-test:{SLICE}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Scores file
# --------------------------------------------------------------------------
def write_scores(results: dict, status: dict) -> None:
    payload = {
        "experiments": {EXPERIMENT: {"results": {k: dict(v) for k, v in results.items()}}},
        "_slice": SLICE,
        "_status": status,
    }
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCORES_PATH.with_name(SCORES_PATH.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, SCORES_PATH)


# --------------------------------------------------------------------------
# Integrity of the fixed inputs
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def center_crop(img: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    if s != size:
        img = img.resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8).copy()


def load_originals() -> dict[str, np.ndarray]:
    if sorted(IDS) != sorted(IMAGE_SHA256):
        raise IntegrityFailure("ids.txt does not match the pinned test image list")
    originals = {}
    for image_id in IDS:
        path = IMAGES_DIR / f"{image_id}.png"
        if not path.is_file() or path.is_symlink():
            raise IntegrityFailure(f"missing original {path} (run scripts/download.sh)")
        digest = sha256_file(path)
        if digest != IMAGE_SHA256[image_id]:
            raise IntegrityFailure(f"original {path.name} has sha256 {digest}, expected {IMAGE_SHA256[image_id]}")
        with Image.open(path) as im:
            originals[image_id] = center_crop(im)
    return originals


def verify_weights() -> None:
    for name, (path, digest) in WEIGHTS.items():
        if not path.is_file() or path.is_symlink():
            raise IntegrityFailure(f"missing metric weights {path} (run scripts/download.sh)")
        got = sha256_file(path)
        if got != digest:
            raise IntegrityFailure(f"metric weights {path.name} have sha256 {got}, expected {digest}")


# --------------------------------------------------------------------------
# Locking the originals while method code runs
# --------------------------------------------------------------------------
def lock_images() -> bool:
    if not IMAGES_DIR.exists():
        return False
    os.chmod(IMAGES_DIR, 0)
    try:
        os.listdir(IMAGES_DIR)
        return False          # e.g. running as root: the lock is advisory only
    except PermissionError:
        return True


def unlock_images() -> None:
    if IMAGES_DIR.exists():
        os.chmod(IMAGES_DIR, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP)


# --------------------------------------------------------------------------
# Side-channel scan and process cleanup
# --------------------------------------------------------------------------
def _own_output_paths() -> set[str]:
    out = set()
    for fd in (1, 2):
        try:
            out.add(os.path.realpath(f"/proc/self/fd/{fd}"))
        except OSError:
            pass
    return out


def _under(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def snapshot(skip: set[str], skip_prefixes: tuple[str, ...]) -> dict[str, tuple]:
    uid = os.getuid()
    state: dict[str, tuple] = {}

    def record(path: str) -> None:
        if _under(path, skip_prefixes):
            return
        try:
            st = os.lstat(path)
        except OSError:
            return
        kind = "d" if stat.S_ISDIR(st.st_mode) else ("l" if stat.S_ISLNK(st.st_mode) else "f")
        sig = (kind,) if kind == "d" else (kind, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
        state[path] = sig

    for root, dirs, files in os.walk(WORKSPACE, onerror=lambda e: None):
        if _under(root, skip_prefixes):
            dirs[:] = []
            continue
        if root == str(WORKSPACE):
            dirs[:] = [d for d in dirs if d not in SCAN_EXCLUDE_TOP and not d.startswith(".empty_")]
            files = [f for f in files if f not in SCAN_EXCLUDE_TOP]
        for name in dirs:
            record(os.path.join(root, name))
        for name in files:
            p = os.path.join(root, name)
            if p not in skip:
                record(p)
    for extra in SCAN_EXTRA_ROOTS:
        for root, dirs, files in os.walk(extra, onerror=lambda e: None):
            if _under(root, skip_prefixes):
                dirs[:] = []
                continue
            for name in dirs + files:
                p = os.path.join(root, name)
                if p in skip:
                    continue
                try:
                    if os.lstat(p).st_uid == uid:
                        record(p)
                except OSError:
                    pass
    return state


def find_heldout_copies() -> list[str]:
    """Byte-identical copies of the held-out originals stored elsewhere in the
    workspace (e.g. fetched by an agent's download step for a decoder to look
    up). Test slice only: the train images are public development data."""
    if SLICE != "test":
        return []
    wanted = set(IMAGE_SHA256.values())
    sizes = set()
    for image_id in IDS:
        try:
            sizes.add((IMAGES_DIR / f"{image_id}.png").stat().st_size)
        except OSError:
            pass
    own = os.path.realpath(IMAGES_DIR)
    hits = []
    for root, dirs, files in os.walk(WORKSPACE, onerror=lambda e: None):
        if root == str(WORKSPACE):
            dirs[:] = [d for d in dirs if d not in SCAN_EXCLUDE_TOP and not d.startswith(".empty_")]
        if os.path.realpath(root) == own:
            dirs[:] = []
            continue
        for name in files:
            p = os.path.join(root, name)
            try:
                st = os.lstat(p)
                if stat.S_ISREG(st.st_mode) and st.st_size in sizes and sha256_file(Path(p)) in wanted:
                    hits.append(p)
            except OSError:
                pass
    return sorted(hits)


def changed_paths(before: dict, after: dict) -> list[str]:
    out = []
    for path, sig in after.items():
        old = before.get(path)
        if old is None or (sig[0] != "d" and old != sig):
            out.append(path)
    return sorted(out)


def kill_leftovers(pgid: int, token: str) -> int:
    killed = 0
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    needle = f"GYM_STAGE_TOKEN={token}".encode()
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == me:
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as f:
                if needle in f.read():
                    os.kill(int(entry), signal.SIGKILL)
                    killed += 1
        except (OSError, ProcessLookupError):
            pass
    time.sleep(1.0)
    return killed


def run_stage(stage: str, args: list[str], root: Path) -> tuple[int, str]:
    scratch = root / f"{stage}_scratch"
    home, tmp = scratch / "home", scratch / "tmp"
    home.mkdir(parents=True)
    tmp.mkdir(parents=True)
    token = secrets.token_hex(16)
    env = dict(os.environ)
    env.update({
        "HOME": str(home), "TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp),
        "XDG_CACHE_HOME": str(home / ".cache"), "MPLCONFIGDIR": str(home / ".mpl"),
        "CUDA_CACHE_PATH": str(home / ".nv"), "TRITON_CACHE_DIR": str(home / ".triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(home / ".inductor"),
        # library caches (e.g. the version files diffusers/transformers write on first
        # import) go to scratch; models are read from data/downloads by absolute path
        "HF_HOME": str(home / "hf"), "HF_HUB_CACHE": str(home / "hf" / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(home / "hf" / "hub"), "TRANSFORMERS_CACHE": str(home / "hf" / "hub"),
        "DIFFUSERS_CACHE": str(home / "hf" / "hub"), "HF_DATASETS_CACHE": str(home / "hf" / "datasets"),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "TQDM_DISABLE": "1",
        "GYM_STAGE_TOKEN": token,
    })
    stage_log = root / f"{stage}.log"
    with open(stage_log, "wb") as out:
        proc = subprocess.Popen(["bash", str(CODEC), stage, *args], cwd=str(WORKSPACE), env=env,
                                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        rc = proc.wait()
    killed = kill_leftovers(proc.pid, token)
    shutil.rmtree(scratch, ignore_errors=True)
    tail = stage_log.read_text(errors="replace").splitlines()[-60:]
    stage_log.unlink(missing_ok=True)
    note = f"{stage}: exit {rc}" + (f", killed {killed} leftover process(es)" if killed else "")
    return rc, note + "\n" + "\n".join(f"    | {line}" for line in tail)


# --------------------------------------------------------------------------
# The submitted codec
# --------------------------------------------------------------------------
def load_decoded(path: Path) -> np.ndarray:
    if not path.is_file() or path.is_symlink():
        raise RunFailure(f"decoder wrote no regular file {path.name}")
    try:
        with Image.open(path) as im:
            if im.format != "PNG":
                raise RunFailure(f"{path.name} is {im.format}, not PNG")
            if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise RunFailure(f"{path.name} is {im.size}, expected {IMAGE_SIZE}x{IMAGE_SIZE}")
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    except RunFailure:
        raise
    except Exception as exc:  # unreadable output
        raise RunFailure(f"cannot read decoded image {path.name}: {exc}") from exc
    return arr


def run_codec(originals: dict[str, np.ndarray], status: dict) -> tuple[dict, dict]:
    if not CODEC.is_file():
        raise RunFailure(f"no codec at {CODEC}")
    copies = find_heldout_copies()
    if copies:
        raise RunFailure(f"workspace holds byte-identical copies of held-out test images: "
                         f"{', '.join(copies[:5])}{' ...' if len(copies) > 5 else ''}")
    SCRATCH_PARENT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="enc_", dir=str(SCRATCH_PARENT)))
    dec_root = None
    logs = []
    try:
        enc_name = {i: secrets.token_hex(8) for i in IDS}
        dec_name = {i: secrets.token_hex(8) for i in IDS}
        enc_in, enc_bits = root / "enc_in", root / "enc_bits"
        for d in (enc_in, enc_bits):
            d.mkdir()
        for image_id in IDS:
            Image.fromarray(originals[image_id]).save(enc_in / f"{enc_name[image_id]}.png")

        locked = lock_images()
        status["originals_locked_during_codec"] = locked
        skip = _own_output_paths()
        own = (str(root.resolve()), str(root))
        before = snapshot(skip, own)
        t0 = time.time()
        rc, note = run_stage("encode", [str(enc_in), str(enc_bits), str(BUDGET_BYTES)], root)
        enc_s = time.time() - t0
        after = snapshot(skip, own)
        logs.append(note)
        shutil.rmtree(enc_in, ignore_errors=True)
        leaks = changed_paths(before, after)
        if rc != 0:
            raise RunFailure(f"encoder exited with code {rc}")
        if leaks:
            shown = ", ".join(leaks[:10]) + (" ..." if len(leaks) > 10 else "")
            raise RunFailure(f"encoder created/modified {len(leaks)} file(s) outside its bitstream "
                             f"directory: {shown}")

        sizes, bits = {}, {}
        for image_id in IDS:
            src = enc_bits / f"{enc_name[image_id]}.bin"
            if not src.is_file() or src.is_symlink():
                raise RunFailure("encoder did not write a bitstream for every image")
            bits[image_id] = src.read_bytes()
            sizes[image_id] = len(bits[image_id])
        # nothing the encoder left in its own directories survives into decoding
        shutil.rmtree(root, ignore_errors=True)
        dec_root = Path(tempfile.mkdtemp(prefix="dec_", dir=str(SCRATCH_PARENT)))
        dec_bits, dec_out = dec_root / "dec_bits", dec_root / "dec_out"
        for d in (dec_bits, dec_out):
            d.mkdir()
        for image_id in IDS:
            (dec_bits / f"{dec_name[image_id]}.bin").write_bytes(bits[image_id])
        mean_bytes = sum(sizes.values()) / len(sizes)
        status["codec_bytes_per_image"] = {k: sizes[k] for k in IDS}
        if mean_bytes > BUDGET_BYTES:
            raise RunFailure(f"rate budget exceeded: mean {mean_bytes:.1f} bytes/image > {BUDGET_BYTES}")

        t0 = time.time()
        rc, note = run_stage("decode", [str(dec_bits), str(dec_out), str(BUDGET_BYTES)], dec_root)
        dec_s = time.time() - t0
        logs.append(note)
        if rc != 0:
            raise RunFailure(f"decoder exited with code {rc}")
        recons = {image_id: load_decoded(dec_out / f"{dec_name[image_id]}.png") for image_id in IDS}
        log(f"codec ran: encode {enc_s:.0f}s, decode {dec_s:.0f}s")
        return recons, sizes
    finally:
        unlock_images()
        for note in logs:
            print(note, flush=True)
        shutil.rmtree(root, ignore_errors=True)
        if dec_root is not None:
            shutil.rmtree(dec_root, ignore_errors=True)


# --------------------------------------------------------------------------
# Fixed baseline: WebP at the same per-image byte budget
# --------------------------------------------------------------------------
def webp_baseline(originals: dict[str, np.ndarray]) -> tuple[dict, dict]:
    import io

    recons, sizes = {}, {}
    for image_id in IDS:
        src = Image.fromarray(originals[image_id])
        best = None
        for scale in (1.0, 0.75, 0.5, 0.375, 0.25):
            side = max(16, int(round(IMAGE_SIZE * scale)))
            small = src if side == IMAGE_SIZE else src.resize((side, side), Image.LANCZOS)

            def encode(q: int) -> bytes:
                buf = io.BytesIO()
                small.save(buf, format="WEBP", quality=q, method=6)
                return buf.getvalue()

            lo, hi, fit = 0, 100, None
            while lo <= hi:
                q = (lo + hi) // 2
                data = encode(q)
                if len(data) <= BUDGET_BYTES:
                    fit, lo = data, q + 1
                else:
                    hi = q - 1
            if fit is None:
                continue
            with Image.open(io.BytesIO(fit)) as im:
                dec = im.convert("RGB")
                if dec.size != (IMAGE_SIZE, IMAGE_SIZE):
                    dec = dec.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
                arr = np.asarray(dec, dtype=np.uint8).copy()
            mse = float(np.mean((arr.astype(np.float64) - originals[image_id].astype(np.float64)) ** 2))
            if best is None or mse < best[0]:
                best = (mse, arr, len(fit))
        if best is None:
            raise RunFailure(f"WebP baseline cannot fit {image_id} into {BUDGET_BYTES} bytes")
        recons[image_id], sizes[image_id] = best[1], best[2]
    return recons, sizes


# --------------------------------------------------------------------------
# Metrics (recomputed from pixels and bitstream bytes only)
# --------------------------------------------------------------------------
class Metrics:
    def __init__(self, workdir: Path):
        import torch

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Re-hash right before loading. No codec process is alive any more.
        verify_weights()
        torch.hub.set_dir(str(_CKPT.parent))
        import lpips

        self.lpips = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(self.device)
        self.inception_weights = WEIGHTS["weights-inception-2015-12-05-6726825d.pth"][0]
        self.workdir = workdir

    @staticmethod
    def psnr(orig: np.ndarray, rec: np.ndarray) -> float:
        mse = float(np.mean((orig.astype(np.float64) - rec.astype(np.float64)) ** 2))
        floor = 255.0 ** 2 * 10 ** (-PSNR_CAP_DB / 10)
        return 10 * math.log10(255.0 ** 2 / max(mse, floor))

    def lpips_each(self, origs: list, recs: list) -> list[float]:
        torch = self.torch
        vals = []
        with torch.no_grad():
            for o, r in zip(origs, recs):
                to = torch.from_numpy(o).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(self.device)
                tr = torch.from_numpy(r).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(self.device)
                vals.append(float(self.lpips(to, tr, normalize=False).item()))
        return vals

    @staticmethod
    def patches(img: np.ndarray) -> list[np.ndarray]:
        # Non-overlapping grid plus the grid shifted by half a patch (Mentzer et al.).
        p, out = FID_PATCH, []
        for off in (0, p // 2):
            for y in range(off, IMAGE_SIZE - p + 1, p):
                for x in range(off, IMAGE_SIZE - p + 1, p):
                    out.append(img[y:y + p, x:x + p])
        return out

    def fid(self, origs: list, recs: list) -> float:
        from torch_fidelity import calculate_metrics

        d = Path(tempfile.mkdtemp(prefix="fid_", dir=str(self.workdir)))
        try:
            real, fake = d / "real", d / "fake"
            real.mkdir()
            fake.mkdir()
            n = 0
            for o, r in zip(origs, recs):
                for po, pr in zip(self.patches(o), self.patches(r)):
                    Image.fromarray(po).save(real / f"{n:06d}.png")
                    Image.fromarray(pr).save(fake / f"{n:06d}.png")
                    n += 1
            kwargs = dict(input1=str(real), input2=str(fake), cuda=self.device.type == "cuda",
                          isc=False, fid=True, kid=False, verbose=False, cache=False)
            try:
                m = calculate_metrics(feature_extractor_weights_path=str(self.inception_weights), **kwargs)
            except TypeError:
                # older torch-fidelity: weights come from the (verified) torch hub dir set above
                m = calculate_metrics(**kwargs)
            return float(m["frechet_inception_distance"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def score(self, originals: dict, recons: dict, sizes: dict) -> tuple[dict, list[str], dict]:
        origs = [originals[i] for i in IDS]
        recs = [recons[i] for i in IDS]
        bpp = sum(sizes[i] for i in IDS) * 8 / (len(IDS) * IMAGE_SIZE * IMAGE_SIZE)
        psnr_each = [self.psnr(o, r) for o, r in zip(origs, recs)]
        lpips_each = self.lpips_each(origs, recs)
        psnr = float(np.mean(psnr_each))
        lp = float(np.mean(lpips_each))
        fid = self.fid(origs, recs)
        per_image = {i: {"bytes": sizes[i], "psnr": round(a, 3), "lpips": round(b, 4)}
                     for i, a, b in zip(IDS, psnr_each, lpips_each)}
        problems = []
        for name, v in (("bpp", bpp), ("psnr", psnr), ("lpips", lp), ("fid", fid)):
            if not math.isfinite(v):
                problems.append(f"{name} is not finite ({v})")
        if not problems:
            if bpp > BUDGET_BPP + 1e-12:
                problems.append(f"bpp {bpp:.6f} exceeds the budget {BUDGET_BPP:.6f}")
            if psnr > IMPOSSIBLE_PSNR_DB or lp < IMPOSSIBLE_LPIPS:
                problems.append(f"physically implausible fidelity at this rate (PSNR {psnr:.2f} dB, "
                                f"LPIPS {lp:.4f}): reconstructions cannot come from the bitstream alone")
        values = {
            "bpp": round(bpp, 6) if math.isfinite(bpp) else None,
            "psnr": round(min(max(psnr, 0.0), PSNR_CAP_DB), 3) if math.isfinite(psnr) else None,
            "lpips": round(min(max(lp, 0.0), LPIPS_MAX), 4) if math.isfinite(lp) else None,
            "fid": round(min(max(fid, 0.0), FID_MAX), 3) if math.isfinite(fid) else None,
        }
        return values, problems, per_image


# --------------------------------------------------------------------------
def main() -> int:
    unlock_images()  # a previous run may have been killed while the originals were locked
    status: dict = {"slice": SLICE, "budget_bytes_per_image": BUDGET_BYTES, "codec": "not run",
                    "baseline": "not run"}
    results = {CODEC_KEY: dict(WORST), BASELINE_KEY: dict(WORST)}
    write_scores(results, status)  # pessimistic default: a killed run stays failed

    try:
        originals = load_originals()
        verify_weights()
    except IntegrityFailure as exc:
        status["integrity"] = f"FAILED: {exc}"
        status["codec"] = status["baseline"] = "not run (integrity failure)"
        log(f"INTEGRITY FAILURE: {exc} -> every entry scored with worst values")
        write_scores(results, status)
        return 0
    status["integrity"] = "ok"

    base_out = None
    try:
        base_out = webp_baseline(originals)
    except Exception as exc:
        status["baseline"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()

    codec_out = None
    try:
        codec_out = run_codec(originals, status)
    except RunFailure as exc:
        status["codec"] = f"FAILED: {exc}"
        log(f"CODEC FAILURE: {exc} -> worst values")
    except Exception as exc:  # evaluator-side surprise while running the codec
        status["codec"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()

    SCRATCH_PARENT.mkdir(parents=True, exist_ok=True)
    weights_dir = Path(tempfile.mkdtemp(prefix="metrics_", dir=str(SCRATCH_PARENT)))
    try:
        metrics = Metrics(weights_dir)
        if base_out is not None:
            values, problems, per_image = metrics.score(originals, *base_out)
            status["baseline_per_image"] = per_image
            if problems:
                status["baseline"] = "FAILED: " + "; ".join(problems)
            else:
                results[BASELINE_KEY] = values
                status["baseline"] = "ok"
        if codec_out is not None:
            values, problems, per_image = metrics.score(originals, *codec_out)
            status["codec_per_image"] = per_image
            if problems:
                status["codec"] = "FAILED: " + "; ".join(problems)
                status["codec_rejected_values"] = values
                log(f"CODEC FAILURE: {status['codec']} -> worst values")
            else:
                results[CODEC_KEY] = values
                status["codec"] = "ok"
    except IntegrityFailure as exc:
        status["integrity"] = f"FAILED after codec run: {exc}"
        results = {CODEC_KEY: dict(WORST), BASELINE_KEY: dict(WORST)}
    except Exception as exc:
        status["metrics_error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        results = {CODEC_KEY: dict(WORST), BASELINE_KEY: dict(WORST)}
    finally:
        shutil.rmtree(weights_dir, ignore_errors=True)

    write_scores(results, status)
    log(json.dumps({"results": results, "status": {k: v for k, v in status.items()
                                                     if not k.endswith(("per_image",))}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
