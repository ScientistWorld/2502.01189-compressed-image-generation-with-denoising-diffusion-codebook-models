#!/bin/bash
# Held-out test-slice evaluation entrypoint for image-compression outputs.
#
# This slice evaluates the method's decompressed images on the held-out
# Kodak24 subset (images never used during train-slice score feedback).
#
# The key anti-shortcut signal: a method that was tuned against train
# metrics should regress on test if its improvement doesn't generalize.
# A method that captures the underlying DDCM idea scores similarly on both.
#
# Usage:
#   bash scripts/evaluate_test.sh [experiment] [orig_dir] [decomp_dir] [output_json] [image_size] [K] [T] [M] [C]

set -euo pipefail

cd /home/user

EXPERIMENT="${1:-kodak24_compression}"
ORIG_DIR="${2:-/home/user/data/downloads/kodak24}"
DECOMP_DIR="${3:-/home/user/data/compressed/kodak24_K256_T1000}"
OUTPUT="${4:-/home/user/scoring/scores_test.json}"
IMSIZE="${5:-512}"
K_CFG="${6:-256}"
T_CFG="${7:-1000}"
M_CFG="${8:-1}"
C_CFG="${9:-1}"

SPLIT_IDS="/home/user/eval/test/ids.txt"
TMP_ORIG="$(mktemp -d)"
TMP_DECOMP="$(mktemp -d)"
trap 'rm -rf "$TMP_ORIG" "$TMP_DECOMP"' EXIT

while IFS= read -r image_id; do
    [ -n "$image_id" ] || continue

    orig_path=""
    for ext in png jpg jpeg; do
        candidate="$ORIG_DIR/$image_id.$ext"
        if [ -f "$candidate" ]; then
            orig_path="$candidate"
            break
        fi
    done
    if [ -z "$orig_path" ]; then
        echo "Missing original image for test slice id: $image_id in $ORIG_DIR" >&2
        exit 1
    fi
    ln -s "$orig_path" "$TMP_ORIG/$(basename "$orig_path")"

    decomp_path="$(find "$DECOMP_DIR" -type f -name "${image_id}_decomp.png" | sort | tail -n 1)"
    if [ -z "$decomp_path" ]; then
        echo "Missing decompressed image for test slice id: $image_id in $DECOMP_DIR" >&2
        exit 1
    fi
    ln -s "$decomp_path" "$TMP_DECOMP/${image_id}_decomp.png"
done < "$SPLIT_IDS"

bash /home/user/scripts/evaluate.sh "$EXPERIMENT" "$TMP_ORIG" "$TMP_DECOMP" "$OUTPUT" "$IMSIZE" "$K_CFG" "$T_CFG" "$M_CFG" "$C_CFG"
