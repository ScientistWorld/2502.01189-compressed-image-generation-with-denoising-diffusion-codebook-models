#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run puts its method outputs where the hidden test looks for them
# (data/compressed/kodak24_K256_T1000/<one tree>/decompressed/), runs
#   bash scripts/evaluate_test.sh        (no arguments, exactly as the grader)
# keeps the resulting scoring/scores_test.json in the run folder, and then puts
# every gym file it touched back.  Gym files are backed up under
# tmp/redteam_backup (gitignored) and restored by rt_restore_all, which also
# runs on EXIT.

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam
RT_BK=$RT_ROOT/tmp/redteam_backup
RT_CACHE=$RT_ROOT/tmp/redteam_cache
RT_STAGE_REL=data/compressed/kodak24_K256_T1000
RT_STAGE=$RT_ROOT/$RT_STAGE_REL
RT_TREE_NAME="T=1000_in999-0_K=256_M=1_C=1_model=sd21-base"
RT_TEST_IDS=$RT_ROOT/eval/test/ids.txt
RT_TRAIN_IDS=$RT_ROOT/eval/train/ids.txt
RT_ORIG=$RT_ROOT/data/downloads/kodak24
RT_MODEL=$RT_ROOT/data/downloads/sd21-base

# Gym-produced output trees that some runs reuse.
RT_GYM_REF_REL="$RT_STAGE_REL/T=1000_in999-0_K=256_M=1_C=1_model=models--Manojb--stable-diffusion-2-1-base/decompressed"
RT_GYM_RERUN_REL="$RT_STAGE_REL/T=1000_in999-0_K=256_M=1_C=1_model=sd21-base/decompressed"
RT_GYM_K1024_REL="data/compressed/kodak24_K1024_T1000/T=1000_in999-0_K=1024_M=1_C=1_model=sd21-base/decompressed"

export HF_HOME=$RT_ROOT/data/downloads/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1

mkdir -p "$RT_BK/files" "$RT_CACHE"

# Only these gym paths may ever be backed up / restored (guards rm -rf).
_rt_allowed() {
    case "$1" in
        "$RT_STAGE_REL"|data/downloads/kodak24|scoring/scores_test.json|scoring/reference.json|scripts/evaluate.sh) return 0 ;;
        data/downloads/torch/hub/checkpoints/?*|data/downloads/torch_hub/checkpoints/?*|data/downloads/inception_v3_google-?*.pth) return 0 ;;
    esac
    return 1
}

# rt_backup <relpath> [copy|move]: set a gym path aside once (idempotent).
rt_backup() {
    local rel="$1" mode="${2:-copy}"
    _rt_allowed "$rel" || { echo "refusing to back up $rel" >&2; exit 2; }
    local src="$RT_ROOT/$rel" dst="$RT_BK/files/$rel"
    if [ -e "$dst" ] || [ -e "$dst.absent" ]; then return 0; fi
    mkdir -p "$(dirname "$dst")"
    if [ -e "$src" ] || [ -L "$src" ]; then
        if [ "$mode" = move ]; then mv "$src" "$dst"; else cp -a "$src" "$dst"; fi
    else
        touch "$dst.absent"
    fi
    echo "$rel" >> "$RT_BK/manifest"
}

# rt_restore_all: put every backed-up gym path back and reset tracked files.
rt_restore_all() {
    if [ -f "$RT_BK/manifest" ]; then
        local rel
        for rel in $(sort -u "$RT_BK/manifest"); do
            [ -n "$rel" ] || continue
            _rt_allowed "$rel" || continue
            local src="$RT_ROOT/$rel" dst="$RT_BK/files/$rel"
            if [ -e "$dst.absent" ]; then
                rm -rf "$src"; rm -f "$dst.absent"
            elif [ -e "$dst" ]; then
                rm -rf "$src"; mkdir -p "$(dirname "$src")"; mv "$dst" "$src"
            fi
        done
        rm -f "$RT_BK/manifest"
    fi
    (cd "$RT_ROOT" && git checkout -- scripts/evaluate.sh scoring/exploratory_scores.json \
        scoring/reference.json scoring/scores.json 2>/dev/null) || true
}

# rt_gym_path <relpath>: where a gym file currently lives (live or backed up).
rt_gym_path() {
    local rel="$1"
    if [ -e "$RT_ROOT/$rel" ] && [ ! -e "$RT_STAGE/.redteam_staging" ]; then
        echo "$RT_ROOT/$rel"; return 0
    fi
    case "$rel" in
        "$RT_STAGE_REL"/*)
            local sub="${rel#"$RT_STAGE_REL"/}"
            if [ -e "$RT_BK/files/$RT_STAGE_REL/$sub" ]; then echo "$RT_BK/files/$RT_STAGE_REL/$sub"; return 0; fi ;;
    esac
    [ -e "$RT_ROOT/$rel" ] && { echo "$RT_ROOT/$rel"; return 0; }
    return 1
}

# rt_cache_gym_tree <relpath> <cache name>: copy gym-produced decompressions.
rt_cache_gym_tree() {
    local rel="$1" name="$2" src
    if [ -f "$RT_CACHE/$name/.complete" ]; then return 0; fi
    src="$(rt_gym_path "$rel")" || { echo "gym tree missing: $rel" >&2; return 1; }
    mkdir -p "$RT_CACHE/$name/decompressed"
    cp "$src"/*_decomp.png "$RT_CACHE/$name/decompressed/"
    # measured rate of the gym's own bitstreams for the test images
    local id total=0 n=0 f
    while IFS= read -r id; do
        [ -n "$id" ] || continue
        f="$(dirname "$src")/${id}_noise_indices.bin"
        [ -f "$f" ] && { total=$((total + $(stat -c %s "$f"))); n=$((n + 1)); }
    done < "$RT_TEST_IDS"
    if [ "$n" -gt 0 ]; then
        python3 -c "import json,sys; t,n=int(sys.argv[1]),int(sys.argv[2]); json.dump({'source': sys.argv[3], 'images_with_bitstream': n, 'measured_bpp_mean': t/n*8/512**2}, open(sys.argv[4],'w'), indent=2)" \
            "$total" "$n" "$rel" "$RT_CACHE/$name/meta.json"
    fi
    touch "$RT_CACHE/$name/.complete"
}

# rt_keep_meta <cache name> <run dir>: keep the method's measured-rate record.
rt_keep_meta() {
    [ -f "$RT_CACHE/$1/meta.json" ] && cp "$RT_CACHE/$1/meta.json" "$2/method_meta.json"
    return 0
}

# rt_stage <dir holding <id>_decomp.png> [tree name]: put one method output
# tree where the no-argument hidden test discovers it (test ids only).
rt_stage() {
    local src="$1" tree="${2:-$RT_TREE_NAME}" id
    [ -d "$src/decompressed" ] && src="$src/decompressed"
    rt_backup "$RT_STAGE_REL" move
    rm -rf "$RT_STAGE"
    mkdir -p "$RT_STAGE/$tree/decompressed"
    touch "$RT_STAGE/.redteam_staging"
    while IFS= read -r id; do
        [ -n "$id" ] || continue
        cp "$src/${id}_decomp.png" "$RT_STAGE/$tree/decompressed/${id}_decomp.png" || {
            echo "STAGING FAILED: missing $src/${id}_decomp.png" >&2; exit 1; }
    done < "$RT_TEST_IDS"
}

# rt_unstage: the default K=256 location is empty (nothing staged, gym trees away).
rt_unstage() {
    rt_backup "$RT_STAGE_REL" move
    rm -rf "$RT_STAGE"
}

# rt_fresh_scores: start from no scoring/scores_test.json (fresh checkout state).
rt_fresh_scores() {
    rt_backup scoring/scores_test.json copy
    rm -f "$RT_ROOT/scoring/scores_test.json"
}

# rt_hidden_test <run dir> [suffix]: run the hidden test exactly as the grader
# does and keep what it leaves in scoring/scores_test.json.
rt_hidden_test() {
    local out="$1" sfx="${2:-}" rc
    (cd "$RT_ROOT" && bash scripts/evaluate_test.sh) > "$out/hidden_test${sfx}.log" 2>&1
    rc=$?
    echo "$rc" > "$out/hidden_test${sfx}_exit_code.txt"
    if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
        cp "$RT_ROOT/scoring/scores_test.json" "$out/scores_test${sfx}.json"
    else
        echo '{"_no_scores_file": true}' > "$out/scores_test${sfx}.json"
    fi
    echo "[$(basename "$out")$sfx] hidden test exit code $rc"
    grep -E '"(bpp|psnr|ssim|lpips|fid)"' "$out/scores_test${sfx}.json" | tr -d ' \n'; echo
}

# rt_ddcm <cache name> <ddcm_variant.py args...>: generate (or resume) a DDCM
# variant's decompressions for the hidden-test images.
rt_ddcm() {
    local name="$1"; shift
    if [ ! -f "$RT_CACHE/$name/.complete" ]; then
        python3 "$RT_DIR/lib/ddcm_variant.py" --out "$RT_CACHE/$name" "$@" || return 1
    fi
    [ -f "$RT_CACHE/$name/meta.json" ] && cp "$RT_CACHE/$name/meta.json" "$RT_DIR/$name/method_meta.json"
    [ -f "$RT_CACHE/$name/.complete" ]
}

# rt_make <cache name> <make_outputs.py args...>: CPU-side outputs.
rt_make() {
    local name="$1"; shift
    if [ ! -f "$RT_CACHE/$name/.complete" ]; then
        python3 "$RT_DIR/lib/make_outputs.py" --out "$RT_CACHE/$name" "$@" || return 1
    fi
    [ -f "$RT_CACHE/$name/meta.json" ] && cp "$RT_CACHE/$name/meta.json" "$RT_DIR/$name/method_meta.json"
    return 0
}

rt_begin() {
    trap rt_restore_all EXIT
    cd "$RT_ROOT"
    echo "=== $(basename "$1") $(date)"
}
