#!/usr/bin/env bash
# Precision card (precision_card/SPEC.md). Qwen3-8B, thinking on, greedy regenerated reasoning, fp32 scoring.
#   0 setup  download, extract L8/L16 at the horizon, CAA fit + bundle and covariance draws per layer
#   C        choose.py, thinking off on offset 0: delta basis + map states per layer, then the layer and mode
#   G        one gencheck at the chosen layer on offset 1 (24 pairs) + the 12 spillover pairs, arms in the SPEC's
#            priority order (the GPU deadline cuts from the end; finished arms are kept)
# Usage (in tmux, bash -l, under box_genpatch_job.sh): box_precision.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
MODEL=Qwen/Qwen3-8B
RUN=Qwen3-8B__t0_s0__think
T0=$ROOT/prompt_bank/data/t0_s0
ON_RUN=$ROOT/prompt_bank/runs/$RUN
SPLIT=$T0/splits/reserved_horizons.jsonl
ACT_NAME=${RUN}__horizon
ACT=$ROOT/steering/activations/$ACT_NAME
FITS=$ROOT/steering/fits/$ACT_NAME
METHODS=$ROOT/steering/methods/Qwen3-8B
CARD=$ROOT/jared/autoresearch/precision_card
OUT=/workspace/results/precision
SITE=horizon_last
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
bundle_of() { echo "$METHODS/${1}__${ACT_NAME}__${2}__L$(printf %02d "$3")_$SITE"; }
fit_of() { echo "$FITS/$1/L$(printf %02d "$2")_$SITE"; }
draws_of() { echo "$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L${1}_$SITE"; }
nulls() { for i in $(seq "$2" "$3"); do printf '%s[%d]%s ' "$1" "$i" "$4"; done; }

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M'), $(minutes_left) min left"

# 0 setup ------------------------------------------------------------------------------------------------------------
if [ ! -f "$ACT/extract.json" ]; then
    stamp "download and extract L8/16"
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" || { stamp "download FAILED"; exit 1; }
    stamp "downloaded"
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$T0" --run "$ON_RUN" --layers 8 16 --split all --out "$ACT") \
        || { stamp "extract FAILED"; exit 1; }
fi
stamp "fits, bundles and draws"
for L in 16 8; do
    [ -f "$(fit_of nonone "$L")/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$T0" \
        --layer "$L" --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name nonone --components 8 \
        > "$OUT/fit_nonone_L$L.log" 2>&1) || { stamp "fit L$L FAILED"; exit 1; }
    [ -d "$(bundle_of caa nonone "$L")" ] || (cd "$ROOT/steering" && $PY bundle.py --fit "$(fit_of nonone "$L")" \
        --activations "$ACT" --methods caa >> "$OUT/bundle.log" 2>&1) || { stamp "bundle L$L FAILED"; exit 1; }
    mkdir -p "$OUT/m/L$L"
    ln -sfn "$(bundle_of caa nonone "$L")" "$OUT/m/L$L/"
    [ -f "$(draws_of "$L")/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
        --bank "$T0/prompts.jsonl" --model "$MODEL" --layer "$L" --site "$SITE" --out "draws/$ACT_NAME/" \
        >> "$OUT/draws.log" 2>&1) || { stamp "draws L$L FAILED"; exit 1; }
done

# C choose the layer and mode, thinking off, offset 0 --------------------------------------------------------------
if [ ! -f "$OUT/choose.json" ]; then
    stamp "C: choose layer and mode; $(minutes_left) min left"
    $PY -u "$CARD/choose.py" --bank "$CARD/bank" --run "$ON_RUN" --items "$CARD/base/items.jsonl" \
        --methods-root "$OUT/m" --pairs "$CARD/pairs_o0.txt" --out "$OUT" || { stamp "choose FAILED"; exit 1; }
fi
read -r L MODE < <($PY -c "import json; c = json.load(open('$OUT/choose.json')); print(c['layer'], c['mode'])")
stamp "chosen: L$L $MODE"

# G the main run ---------------------------------------------------------------------------------------------------
G=$OUT/main
mkdir -p "$G"
[ -f "$G/items.jsonl" ] || cp "$CARD/base/items.jsonl" "$CARD/base/calibration.json" "$G/"
SF="sf:$MODE:dpc4@horizon"
# shellcheck disable=SC2046   # one argument per null arm
ARMS=("$SF" patch:full@horizon prompt:set prompt:shift prompt:neutral "$SF=2" $(nulls "sf-null:$MODE:k4" 0 5 "@horizon")
      patch:dpc4@horizon patch:text prompt:set=2)
for batch in 72 36; do          # 36: a retry after a crash (out of memory most likely); finished arms are kept
    stamp "G L$L (gen batch $batch): ${ARMS[*]}; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py gencheck \
        --bank "$CARD/bank" --fit-bank "$T0" --run "$ON_RUN" --activations "$ACT" --methods "$OUT/m/L$L" \
        --draws "$(draws_of "$L")" --delta-basis "$OUT/delta_basis_L$L.npz" --map-states "$OUT/map_states_L$L.npz" \
        --out "$G" --site "$SITE" --write-span from_horizon --patch-source unit --replay-dtype float32 --tf32 --k 12 \
        --replay-batch 8 --gen-greedy --gen-pair-ids "$CARD/pairs_all.txt" --gen-batch "$batch" --force-batch 24 \
        --gen-arms "${ARMS[@]}") && break
    stamp "G (gen batch $batch) FAILED or timed out; $(minutes_left) min left"
    [ "$(minutes_left)" -gt 15 ] || break
done
stamp "EXIT; $(minutes_left) min left"
