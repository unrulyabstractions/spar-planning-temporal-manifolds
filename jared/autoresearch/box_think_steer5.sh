#!/usr/bin/env bash
# Thinking on, round 5 (SPEC_think_steer5.md): push along one horizon direction learned on numbers (trend, fit on T0's
# extraction prompts at the unit token, scratch/shared_direction.py) at the horizon's last token, against
# covariance-matched random directions at the same strength. Qwen3-8B, greedy regenerated reasoning, fp32 scoring,
# T0 offset 0 (24 pairs = 48 items); every noop is reused from rounds 1 and 4. Stages:
#   0 setup  extract L16, CAA fit + bundle (the strength unit and the nulls' reference), draws; the trend bundle
#   X        explicit (T0, the unit token): trend and 2 nulls at x = 1.0, then at x = 0.3 only if 1.0 fails the gate
#   gate     after each x: trend odd y with a CI above 0 that beats both nulls (shared_direction.py gate)
#   P        implied and vague (the phrase's last token): trend and the same 2 nulls at the gated x; skipped if none
# Usage (in tmux, bash -l, under box_genpatch_job.sh): [STAGES=implied_only] box_think_steer5.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
MODEL=Qwen/Qwen3-8B
RUN=Qwen3-8B__t0_s0__think
BANK=$ROOT/prompt_bank/data/t0_s0
ON_RUN=$ROOT/prompt_bank/runs/$RUN
SPLIT=$BANK/splits/reserved_horizons.jsonl
ACT_NAME=${RUN}__horizon
ACT=$ROOT/steering/activations/$ACT_NAME
FITS=$ROOT/steering/fits/$ACT_NAME
METHODS=$ROOT/steering/methods/Qwen3-8B
SCRATCH=$ROOT/jared/autoresearch/scratch
BASE_SRC=$SCRATCH/think_th_o0                  # box th's T0 offset-0 items, calibration and noop
PHRASE_SRC=$SCRATCH/think4_et                  # round 4's implied and vague items, runs, calibration and noops
BANKS=$ROOT/jared/autoresearch/implied_banks
OUT=/workspace/results/think5
BASE=$OUT/base
SITE=horizon_last
L=16
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
BUNDLE=$METHODS/caa__${ACT_NAME}__nonone__L${L}_$SITE
FIT=$FITS/nonone/L${L}_$SITE
DRAWS=$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L${L}_$SITE
arms() { printf '%s ' "trend@$SITE=$1" "covariance[0]@$SITE=$1" "covariance[1]@$SITE=$1"; }   # x

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M'), $(minutes_left) min left"

# 0 setup ------------------------------------------------------------------------------------------------------------
if [ ! -f "$ACT/extract.json" ]; then
    stamp "download and extract L$L"
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" || { stamp "download FAILED"; exit 1; }
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$BANK" --run "$ON_RUN" --layers $L --split all --out "$ACT") \
        || { stamp "extract FAILED"; exit 1; }
fi
stamp "fit, bundles and draws"
[ -f "$FIT/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$BANK" --layer $L \
    --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name nonone --components 8 \
    > "$OUT/fit_nonone_L$L.log" 2>&1) || { stamp "fit FAILED"; exit 1; }
[ -d "$BUNDLE" ] || (cd "$ROOT/steering" && $PY bundle.py --fit "$FIT" --activations "$ACT" --methods caa \
    >> "$OUT/bundle.log" 2>&1) || { stamp "bundle FAILED"; exit 1; }
mkdir -p "$OUT/m/L$L"
ln -sfn "$BUNDLE" "$OUT/m/L$L/"
[ -d "$OUT/m/L$L/trend" ] || $PY "$SCRATCH/shared_direction.py" bundle "$SCRATCH/trend_L16.npz" --ref "$BUNDLE" \
    --out "$OUT/m/L$L/trend" || { stamp "trend bundle FAILED"; exit 1; }
[ -f "$DRAWS/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
    --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer $L --site "$SITE" --out "draws/$ACT_NAME/" \
    >> "$OUT/draws.log" 2>&1) || { stamp "draws FAILED"; exit 1; }
[ -d "$BASE" ] || cp -r "$BASE_SRC" "$BASE"

share() {   # from-dir to-dir: the items, calibration and noop (symlinks), and the run if the base has one
    mkdir -p "$2/gencheck/traces"
    for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json run gencheck/none.jsonl \
             gencheck/traces/none.s0.jsonl; do
        [ -e "$1/$f" ] && ln -sfn "$1/$f" "$2/$f"
    done
    return 0
}
gen() {   # out-dir bank run extra-flags-word arms...
    local out=$1 bank=$2 run=$3 extra=$4; shift 4
    stamp "$(basename "$out"): $*; $(minutes_left) min left"
    # shellcheck disable=SC2086   # extra: a few flags, word-split on purpose
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py items calibrate gencheck \
        --bank "$bank" --run "$run" --activations "$ACT" --methods "$OUT/m/L$L" --draws "$DRAWS" --out "$out" \
        --site "$SITE" --write-span from_horizon $extra --replay-dtype float32 --tf32 --k 12 --replay-batch 8 \
        --gen-greedy --gen-pairs 24 --gen-batch 48 --gen-pair-offset 0 --gen-arms "$@") \
        || stamp "$(basename "$out") FAILED or timed out"
}

# X explicit: does the push move numbers at all, beyond random directions of its size? ------------------------------------
# x = 1.0 first: the gate takes the largest passing x, so x = 0.3 runs only when 1.0 fails (saves ~30 min of budget).
# STAGES=implied_only skips the gate: implied at x = 1.0 alone. That stage ran after x = 1.0 failed on explicit, because
# T0's items are confident (mean y -4.7), while implied's sit near the boundary (-0.75) where the phrase patch moved them.
XS=none
PHRASES="implied vague"
if [ "${STAGES:-main}" = implied_only ]; then
    XS=1.0
    PHRASES=implied
fi
for x in 1.0 0.3; do
    [ "$XS" != none ] && break
    share "$BASE" "$OUT/X$x"
    gen "$OUT/X$x" "$BANK" "$ON_RUN" "--extraction-index $ACT/index.jsonl --patch-source unit" $(arms $x)
    XS=$(cd "$ROOT/evaluation" && $PY "$SCRATCH/shared_direction.py" gate "$x=$OUT/X$x" \
         --nulls "covariance[0]" "covariance[1]" 2>> "$OUT/gate.log") || XS=none
    cat "$OUT/gate.log"
    stamp "gate at x = $x: $XS"
    [ "$XS" != none ] && break
done

# P phrases: the same push at the phrase's last token ----------------------------------------------------------------------
if [ "$XS" != none ]; then
    for t in $PHRASES; do
        share "$PHRASE_SRC/$t" "$OUT/P/$t"
        gen "$OUT/P/$t" "$BANKS/$t" "$OUT/P/$t/run" "--fit-bank $BANK --patch-source ladder" $(arms "$XS")
    done
else
    stamp "no strength passed on explicit horizons: the phrase stage would not be interpretable, skipped"
fi
stamp "EXIT=0; $(minutes_left) min left"
