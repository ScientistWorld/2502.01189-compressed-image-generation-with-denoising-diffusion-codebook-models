#!/bin/bash
# Standard evaluation entrypoint for image-compression outputs.
#
# Usage:
#   bash scripts/evaluate.sh [experiment] [orig_dir] [decomp_dir] [output_json] [image_size] [K] [T] [M] [C] [bpp]
#
# The optional bpp argument is for generic codecs whose compressed size is
# measured directly rather than derived from K/T/M/C metadata.

set -euo pipefail

cd /home/user

export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE="$HF_HOME"
export TORCH_HOME=/home/user/data/downloads/torch
export TORCH_HUB_DIR=/home/user/data/downloads/torch_hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_FIDELITY_WEIGHTS=/home/user/data/downloads/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth

EXPERIMENT="${1:-kodak24_compression}"
ORIG_DIR="${2:-/home/user/data/downloads/kodak24}"
DECOMP_DIR="${3:-/home/user/data/compressed/kodak24_K256_T1000}"
OUTPUT="${4:-/home/user/scoring/scores.json}"
IMSIZE="${5:-512}"
K_CFG="${6:-256}"
T_CFG="${7:-1000}"
M_CFG="${8:-1}"
C_CFG="${9:-1}"
BPP_OVERRIDE="${10:-}"

EXTRA_ARGS=()
if [ -n "$BPP_OVERRIDE" ]; then
    EXTRA_ARGS=(--bpp "$BPP_OVERRIDE")
fi

python3 /home/user/eval/compression_eval.py \
    --experiment "$EXPERIMENT" \
    --orig-dir "$ORIG_DIR" \
    --decomp-dir "$DECOMP_DIR" \
    --output "$OUTPUT" \
    --image-size "$IMSIZE" \
    --K "$K_CFG" \
    --T "$T_CFG" \
    --M "$M_CFG" \
    --C "$C_CFG" \
    "${EXTRA_ARGS[@]}"
