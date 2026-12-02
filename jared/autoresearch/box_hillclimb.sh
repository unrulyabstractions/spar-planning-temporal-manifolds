#!/usr/bin/env bash
# One hill-climb sweep after box_genpatch.sh (genpatch2): gencheck arms in a fresh out dir that reuses genpatch2's
# activations, bundles, draws, items and calibration. On pair offset 0 (the genpatch2 pairs) the regenerated noop is
# reused too; any other offset takes a disjoint set of 24 pairs and regenerates its own noop (choose on offset 0,
# confirm on the other).
# Usage (in tmux, bash -l): box_hillclimb.sh <deadline unix> <sweep name> <m12|m16> <pair offset> <arm>...
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}; NAME=${2:?sweep name}; LAYER=${3:?m12 or m16}; OFFSET=${4:?pair offset}; shift 4
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
RUN=Qwen3-8B__t0_s0__think
BANK=$ROOT/prompt_bank/data/t0_s0
ACT=$ROOT/steering/activations/${RUN}__horizon
SRC=/workspace/results/genpatch2
OUT=/workspace/results/hillclimb/$NAME
SITE=horizon_last
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DRAWS=$ROOT/evaluation/draws/${RUN}__horizon/Qwen3-8B/L${LAYER#m}_$SITE
mkdir -p "$OUT/run/gencheck"
for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json n0_check.json; do
    [ -e "$SRC/run/$f" ] && ln -sfn "$SRC/run/$f" "$OUT/run/$f"
done
[ "$OFFSET" = 0 ] && ln -sfn "$SRC/run/gencheck/none.jsonl" "$OUT/run/gencheck/none.jsonl"
echo "== $(date '+%H:%M:%S') sweep $NAME ($LAYER, pair offset $OFFSET): $*"
cd "$ROOT/evaluation" && timeout $(( DEADLINE - $(date +%s) )) $PY -u replay_eval.py gencheck \
    --bank "$BANK" --run "$ROOT/prompt_bank/runs/$RUN" --activations "$ACT" --extraction-index "$ACT/index.jsonl" \
    --methods "$SRC/$LAYER" --draws "$DRAWS" --out "$OUT/run" --site "$SITE" --write-span from_horizon \
    --replay-dtype float32 --tf32 --replay-batch 8 \
    --gen-greedy --gen-pairs 24 --gen-pair-offset "$OFFSET" --gen-batch 48 --gen-arms "$@"
echo "== $(date '+%H:%M:%S') sweep $NAME EXIT=$?"
