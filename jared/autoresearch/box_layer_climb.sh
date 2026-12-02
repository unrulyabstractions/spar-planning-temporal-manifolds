#!/usr/bin/env bash
# Hill-climb on the patch layer, after box_genpatch.sh (genpatch2). With the reasoning regenerated, patch:full at L16
# moves y no more than its nulls while patch:text moves it by ~4 logit: a one-layer patch leaves the horizon's keys and
# values below it untouched, so the new reasoning can still read the original horizon there. Patching lower leaves
# less of it. Steps, each skipped when its output exists:
#   1 extract L8 and L4 (a new activations dir: extractions are records)
#   2 fit and bundle curve-displace k = 8 at both layers; shared draws at both
#   3 gencheck patch:full at L8, then L4; patch:curve-displace at L8, then L4 (a sweep dir per layer under
#     results/hillclimb/, reusing genpatch2's items, calibration and regenerated noop: the same 24 pairs)
#   4 the k8 null bases [0..3] at the layer whose curve patch has the larger odd part (y+ - y-) / 2
# Usage (in tmux, bash -l): box_layer_climb.sh <deadline unix time>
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
ACT_NAME=${RUN}__horizonlo
ACT=$ROOT/steering/activations/$ACT_NAME
FITS=$ROOT/steering/fits/$ACT_NAME
METHODS=$ROOT/steering/methods/Qwen3-8B
SRC=/workspace/results/genpatch2/run
OUT=/workspace/results/hillclimb
SITE=horizon_last
K_CURVE=8
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
pad() { printf '%02d' "$1"; }                # fits and bundles name layers L04; draws L4

stamp "layer climb start; $(minutes_left) min left"
if [ ! -f "$ACT/extract.json" ]; then
    stamp "extract L8 L4"
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$BANK" --run "$BASE" --layers 8 4 --split all --out "$ACT") \
        || { stamp "extract FAILED"; exit 1; }
fi

for L in 8 4; do
    fit=$FITS/nonone/L$(pad $L)_$SITE
    bundle=$METHODS/curve-displace__${ACT_NAME}__nonone__L$(pad $L)_$SITE
    [ -f "$fit/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$BANK" --layer "$L" \
        --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name nonone --components "$K_CURVE" \
        > "$OUT/fit_L$L.log" 2>&1) || { stamp "fit L$L FAILED"; exit 1; }
    [ -d "$bundle" ] || (cd "$ROOT/steering" && $PY bundle.py --fit "$fit" --activations "$ACT" \
        --methods curve-displace >> "$OUT/bundle.log" 2>&1) || { stamp "bundle L$L FAILED"; exit 1; }
    draws=$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L${L}_$SITE
    [ -f "$draws/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
        --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer "$L" --site "$SITE" --out "draws/$ACT_NAME/" \
        >> "$OUT/draws.log" 2>&1) || { stamp "draws L$L FAILED"; exit 1; }
    mkdir -p "$OUT/m$L" "$OUT/L$L/run/gencheck"
    ln -sfn "$bundle" "$OUT/m$L/"
    for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json n0_check.json; do
        [ -e "$SRC/$f" ] && ln -sfn "$SRC/$f" "$OUT/L$L/run/$f"
    done
    ln -sfn "$SRC/gencheck/none.jsonl" "$OUT/L$L/run/gencheck/none.jsonl"
done

gen() {   # layer arms...
    local L=$1; shift
    stamp "L$L generate: $*; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py gencheck \
        --bank "$BANK" --run "$BASE" --activations "$ACT" --extraction-index "$ACT/index.jsonl" \
        --methods "$OUT/m$L" --draws "$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L${L}_$SITE" --out "$OUT/L$L/run" \
        --site "$SITE" --write-span from_horizon --replay-dtype float32 --tf32 --replay-batch 8 \
        --gen-greedy --gen-pairs 24 --gen-batch 48 --gen-arms "$@") || stamp "L$L FAILED or timed out"
}
gen 8 patch:full
gen 4 patch:full
gen 8 patch:curve-displace
gen 4 patch:curve-displace

odd() {   # layer -> the curve patch's mean (y+ - y-) / 2 over items parsed in both, or -inf
    $PY - "$OUT/L$1/run/gencheck" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
try:
    y = [{r["uid"]: r["y"] for r in map(json.loads, open(d / f"patch:curve-displace{s}.jsonl")) if r["y"] is not None}
         for s in "+-"]
    both = [u for u in y[0] if u in y[1]]
    print(sum(y[0][u] - y[1][u] for u in both) / 2 / len(both))
except (OSError, ZeroDivisionError):
    print("-inf")
EOF
}
O8=$(odd 8); O4=$(odd 4)
BEST=$($PY -c "import sys; print(8 if float(sys.argv[1]) >= float(sys.argv[2]) else 4)" "$O8" "$O4")
stamp "curve odd part: L8 $O8, L4 $O4 -> nulls at L$BEST"
gen "$BEST" "patch-null:k$K_CURVE[0]" "patch-null:k$K_CURVE[1]" "patch-null:k$K_CURVE[2]" "patch-null:k$K_CURVE[3]"
stamp "EXIT=0; $(minutes_left) min left"
