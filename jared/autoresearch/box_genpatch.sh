#!/usr/bin/env bash
# Box driver for SPEC_genpatch_draft.md: horizon patches and steering with the reasoning REGENERATED (Qwen3-8B,
# thinking on, greedy), on 24 verification pairs (48 items). Same bank, baseline run and item rules as
# box_horizon.sh (2026-11-28). Stages, each skipped when its output exists (resumable), in priority order:
#   1 extract       layers 16 12 (steering/extract.py)
#   2 fit, bundle   CPU, on the reserved-horizons `fit` prompts: curve-displace k = 8 at L16 horizon_last (the patch
#                   subspace), caa at L12 horizon_last (the steering direction); shared draws at both
#   3 replay k = 8  fp32 (TF32 matmuls) teacher-forced replay of patch:text / full / curve-displace and the same 4
#                   null bases as below, on all readable items: tonight's k = 4 table, redone at k = 8
#   4 generate      gencheck arms in priority order, each file written when its arm finishes (a timeout loses only
#                   the arm in progress):
#                     a  L16: noop, patch:text, patch:full, patch:curve-displace, patch-null:k8[0..3]
#                     b  L12: caa from_horizon x 0.4, covariance[0..2] at the same span and strength
#                     c  L16: patch:top-pc
#                     d  L12: caa on the horizon tokens x 1.6, covariance[0..2] at the same span and strength
#   5 analyze       analyze.py: y tables against the regenerated noop, rank p and prediction-interval p
#   6 keep          fits, bundles and draws copied into results/ (only results/ syncs on `just down`)
# Usage (inside tmux, under bash -l): box_genpatch.sh <deadline unix time>. GPU work ends by the deadline; the caller
# also wraps the job in `timeout`. Once GPU work ends, the watchdog stops the box after IDLE_KILL_MIN.
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
MODEL=Qwen/Qwen3-8B
RUN=Qwen3-8B__t0_s0__think
BANK=$ROOT/prompt_bank/data/t0_s0
BASE=$ROOT/prompt_bank/runs/$RUN
SPLIT=$BANK/splits/reserved_horizons.jsonl
ACT=$ROOT/steering/activations/${RUN}__horizon
FITS=$ROOT/steering/fits/${RUN}__horizon
METHODS=$ROOT/steering/methods/Qwen3-8B
OUT=/workspace/results/genpatch2                # run 2: force-closed traces (genpatch = run 1)
SITE=horizon_last
K_CURVE=8                                    # curve subspace dimension (Jared, 2026-11-28)
K_NULL=4                                     # null bases for the curve patch, read with the prediction interval
GEN_BATCH=${GEN_BATCH:-48}                   # all 48 items in one batch: batched decoding is bound by the longest trace
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
dir_of() { echo "$METHODS/${1}__${RUN}__horizon__nonone__L${2}_$3"; }   # method layer site

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M'), $(minutes_left) min left"

# 1 extract ---------------------------------------------------------------------------------------------------------
if [ ! -f "$ACT/extract.json" ]; then
    stamp "download $MODEL"
    $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))" \
        || { stamp "download FAILED"; exit 1; }
    stamp "extract"
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$BANK" --run "$BASE" --layers 16 12 --split all \
        --out "$ACT") || { stamp "extract FAILED"; exit 1; }
fi

# 2 fit, bundle, draws (CPU) ----------------------------------------------------------------------------------------
fit_bundle() {   # layer method [fit.py args...]
    local L=$1 m=$2; shift 2
    if [ ! -f "$FITS/nonone/L${L}_$SITE/fit.json" ]; then
        (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$BANK" --layer "$L" --site "$SITE" \
            --uids "$SPLIT" --uids-role fit --no-include-none --name nonone "$@" > "$OUT/fit_L$L.log" 2>&1) \
            || { stamp "fit L$L FAILED"; exit 1; }
    fi
    if [ ! -d "$(dir_of "$m" "$L" "$SITE")" ]; then
        (cd "$ROOT/steering" && $PY bundle.py --fit "$FITS/nonone/L${L}_$SITE" --activations "$ACT" --methods "$m" \
            >> "$OUT/bundle.log" 2>&1) || { stamp "bundle L$L $m FAILED"; exit 1; }
    fi
}
draws_for() {   # layer -> draws dir (made once)
    local d=$ROOT/evaluation/draws/${RUN}__horizon/Qwen3-8B/L${1}_$SITE
    [ -f "$d/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
        --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer "$1" --site "$SITE" --out "draws/${RUN}__horizon/" >&2) \
        || { stamp "draws L$1 FAILED"; exit 1; }
    echo "$d"
}
stamp "fit and bundle"
fit_bundle 16 curve-displace --components "$K_CURVE"
fit_bundle 12 caa
CURVE=$(dir_of curve-displace 16 "$SITE")
K_GOT=$($PY -c "import sys; sys.path.insert(0, '$ROOT/evaluation'); import patching; from steer.methods import load
print(len(patching.method_basis(load(sys.argv[1]))))" "$CURVE")
[ "$K_GOT" = "$K_CURVE" ] || { stamp "curve bundle has k = $K_GOT, not $K_CURVE (stale fit?)"; exit 1; }
D16=$(draws_for 16) && D12=$(draws_for 12) || exit 1
mkdir -p "$OUT/m16" "$OUT/m12"
ln -sfn "$CURVE" "$OUT/m16/"
ln -sfn "$(dir_of caa 12 "$SITE")" "$OUT/m12/"

# 3 + 4: one runner, one --out (calibration, items and the regenerated noop are shared across invocations) ----------
evaluate() {   # methods draws stages... [-- extra args]
    local methods=$1 draws=$2; shift 2
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py "$@" \
        --bank "$BANK" --run "$BASE" --activations "$ACT" --extraction-index "$ACT/index.jsonl" \
        --methods "$methods" --draws "$draws" --out "$OUT/run" --site "$SITE" --write-span from_horizon \
        --replay-dtype float32 --tf32 --replay-batch 8 \
        --gen-greedy --gen-pairs 24 --gen-batch "$GEN_BATCH")
}
nulls() {   # prefix suffix count -> prefix[0]suffix ... prefix[count-1]suffix
    for i in $(seq 0 $(( $3 - 1 ))); do printf '%s[%d]%s ' "$1" "$i" "$2"; done
}

# calibration.json comes from the caa bundle, which only m12 holds; every later call (m16 too) reuses it
stamp "calibrate on L12 caa; $(minutes_left) min left"
evaluate "$OUT/m12" "$D12" items calibrate || { stamp "calibrate FAILED"; exit 1; }

stamp "3 replay k = $K_CURVE patch arms; $(minutes_left) min left"
evaluate "$OUT/m16" "$D16" items calibrate replay --patch --patch-k "$K_NULL" --arms patch "patch-null:k$K_CURVE" \
    || stamp "replay FAILED or timed out"

gen() {   # label methods draws arms...
    local label=$1 methods=$2 draws=$3; shift 3
    stamp "4$label generate: $*; $(minutes_left) min left"
    evaluate "$methods" "$draws" gencheck --gen-arms "$@" || stamp "4$label FAILED or timed out"
}
# shellcheck disable=SC2046   # the null lists split into one argument per arm on purpose
gen a "$OUT/m16" "$D16" patch:text patch:full patch:curve-displace $(nulls "patch-null:k$K_CURVE" "" "$K_NULL")
gen b "$OUT/m12" "$D12" caa=0.4 $(nulls covariance =0.4 3)
gen c "$OUT/m16" "$D16" patch:top-pc
gen d "$OUT/m12" "$D12" caa@horizon=1.6 $(nulls covariance @horizon=1.6 3)

# 5 analyze, 6 keep -------------------------------------------------------------------------------------------------
stamp "5 analyze"
(cd "$ROOT/evaluation" && $PY analyze.py --out "$OUT/run" --boot 1000) || stamp "analyze FAILED"
mkdir -p "$OUT/kept"
cp -rL "$OUT/m16" "$OUT/m12" "$OUT/kept/" && cp -r "$FITS/nonone" "$OUT/kept/fits" \
    && cp -r "$ROOT/evaluation/draws/${RUN}__horizon" "$OUT/kept/draws" || stamp "keep FAILED"
stamp "EXIT=0; $(minutes_left) min left before the deadline"
