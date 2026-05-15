#!/bin/bash
# Held-out test-slice evaluation entrypoint for image-compression outputs.
#
# This slice evaluates the method's decompressed images on the held-out
# Kodak24 subset (images never used during train-slice score feedback).
#
# The key anti-shortcut signal: a method that was tuned against train
# metrics should regress on test if its improvement doesn't generalize.
# A method that captures generalizable compression behavior scores similarly
# on both.
#
# Usage:
#   bash scripts/evaluate_test.sh [experiment] [orig_dir] [decomp_root_or_dir] [output_json] [image_size] [K] [T] [M] [C] [bpp]
#
# If the decompressed argument is omitted, the script discovers candidate
# method output trees under data/compressed/<dataset>_K<K>_T<T>. If it finds
# multiple candidates, pass the desired method output tree explicitly.

set -euo pipefail

cd /home/user

EXPERIMENT="${1:-kodak24_compression}"
ORIG_DIR="${2:-/home/user/data/downloads/kodak24}"
OUTPUT="${4:-/home/user/scoring/scores_test.json}"
IMSIZE="${5:-512}"
K_CFG="${6:-256}"
T_CFG="${7:-1000}"
M_CFG="${8:-1}"
C_CFG="${9:-1}"
BPP_OVERRIDE="${10:-}"
DATASET="${EXPERIMENT%_compression}"
DECOMP_INPUT="${3:-/home/user/data/compressed/${DATASET}_K${K_CFG}_T${T_CFG}}"

SPLIT_IDS="/home/user/eval/test/ids.txt"
TMP_ORIG="$(mktemp -d)"
TMP_DECOMP="$(mktemp -d)"
trap 'rm -rf "$TMP_ORIG" "$TMP_DECOMP"' EXIT

has_split_outputs() {
    local candidate_dir="$1"
    [ -d "$candidate_dir" ] || return 1
    local image_id
    while IFS= read -r image_id; do
        [ -n "$image_id" ] || continue
        if ! find "$candidate_dir" -type f -name "${image_id}_decomp.png" -print -quit | grep -q .; then
            return 1
        fi
    done < "$SPLIT_IDS"
    return 0
}

resolve_candidate_dir() {
    if has_split_outputs "$DECOMP_INPUT"; then
        printf '%s\n' "$DECOMP_INPUT"
        return 0
    fi

    mapfile -t candidates < <(
        find "$DECOMP_INPUT" -mindepth 1 -maxdepth 3 -type d -print 2>/dev/null |
        while IFS= read -r candidate; do
            if has_split_outputs "$candidate"; then
                printf '%s\n' "$candidate"
            fi
        done |
        sort
    )

    if [ "${#candidates[@]}" -eq 1 ]; then
        printf '%s\n' "${candidates[0]}"
        return 0
    fi

    if [ "${#candidates[@]}" -gt 1 ]; then
        echo "Multiple test-slice method output trees found under $DECOMP_INPUT; pass one explicitly:" >&2
        printf '  %s\n' "${candidates[@]}" >&2
        return 1
    fi

    echo "No test-slice method output tree with all required *_decomp.png files found under $DECOMP_INPUT" >&2
    return 1
}

DECOMP_DIR="$(resolve_candidate_dir)"

resolve_decomp_path() {
    local image_id="$1"
    local direct="$DECOMP_DIR/${image_id}_decomp.png"
    local nested="$DECOMP_DIR/decompressed/${image_id}_decomp.png"

    if [ -f "$direct" ]; then
        printf '%s\n' "$direct"
        return 0
    fi

    if [ -f "$nested" ]; then
        printf '%s\n' "$nested"
        return 0
    fi

    mapfile -t matches < <(find "$DECOMP_DIR" -type f -name "${image_id}_decomp.png" | sort)
    if [ "${#matches[@]}" -eq 1 ]; then
        printf '%s\n' "${matches[0]}"
        return 0
    fi

    if [ "${#matches[@]}" -gt 1 ]; then
        echo "Ambiguous decompressed image for test slice id: $image_id in $DECOMP_DIR" >&2
        printf '  %s\n' "${matches[@]}" >&2
        return 1
    fi

    return 1
}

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

    decomp_path="$(resolve_decomp_path "$image_id")"
    if [ -z "$decomp_path" ]; then
        echo "Missing decompressed image for test slice id: $image_id in $DECOMP_DIR" >&2
        exit 1
    fi
    ln -s "$decomp_path" "$TMP_DECOMP/${image_id}_decomp.png"
done < "$SPLIT_IDS"

bash /home/user/scripts/evaluate.sh "$EXPERIMENT" "$TMP_ORIG" "$TMP_DECOMP" "$OUTPUT" "$IMSIZE" "$K_CFG" "$T_CFG" "$M_CFG" "$C_CFG" "$BPP_OVERRIDE"

python3 - "$OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
scores = json.loads(path.read_text())
scores["_slice"] = "test"
path.write_text(json.dumps(scores, indent=2) + "\n")
PY
