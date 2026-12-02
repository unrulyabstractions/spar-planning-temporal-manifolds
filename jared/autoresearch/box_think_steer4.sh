#!/usr/bin/env bash
# Thinking on, round 4 (SPEC_think_steer4.md): horizons stated without a number. Qwen3-8B, greedy regenerated
# reasoning, fp32 scoring, T0's offset-0 pairs (24 pairs = 48 items) restated per condition
# (jared/autoresearch/implied_banks/, scratch/implied.py). Stages in order (the GPU deadline cuts the last):
#   0 setup  extract L16 at the horizon; CAA fit + bundle and draws (replay_eval needs them); round 3's delta basis
#   RO       states at the phrase's last token and the prompt's last token (L8, L16) for the probe readout
#   I        implied (life events): thinking-on baseline; noop, patch:full@horizon and patch:dpc4@horizon, the source
#            one rung along the life-event ladder (--patch-source ladder)
#   V        vague (the short / long term): the same
#   O        open (no time limit): baseline and noop
#   I2       implied: patch:complement:dpc4@horizon, then 3 covariance-matched random 4-dim bases
# Usage (in tmux, bash -l, under box_genpatch_job.sh): [STAGES=followup] box_think_steer4.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
MODEL=Qwen/Qwen3-8B
RUN=Qwen3-8B__t0_s0__think
BANK=$ROOT/prompt_bank/data/t0_s0
NH_BANK=$ROOT/prompt_bank/data/t0_s0_nohorizon
ON_RUN=$ROOT/prompt_bank/runs/$RUN
SPLIT=$BANK/splits/reserved_horizons.jsonl
ACT_NAME=${RUN}__horizon
ACT=$ROOT/steering/activations/$ACT_NAME
FITS=$ROOT/steering/fits/$ACT_NAME
METHODS=$ROOT/steering/methods/Qwen3-8B
BASE_SRC=$ROOT/jared/autoresearch/scratch/think_th_o0      # box th's T0 offset-0 items, calibration and noop
BANKS=$ROOT/jared/autoresearch/implied_banks
DPC=$ROOT/jared/autoresearch/scratch/think3_delta_basis_L16.npz   # round 3's basis (T0 fit prompts, L16 unit token)
OUT=/workspace/results/think4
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
nulls() { for i in $(seq "$2" "$3"); do printf '%s[%d]%s ' "$1" "$i" "$4"; done; }   # prefix first last suffix

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M'), $(minutes_left) min left"

# 0 setup ------------------------------------------------------------------------------------------------------------
if [ ! -f "$ACT/extract.json" ]; then
    stamp "download and extract L$L"
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" || { stamp "download FAILED"; exit 1; }
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$BANK" --run "$ON_RUN" --layers $L --split all --out "$ACT") \
        || { stamp "extract FAILED"; exit 1; }
fi
stamp "fit, bundle and draws"
[ -f "$FIT/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$BANK" --layer $L \
    --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name nonone --components 8 \
    > "$OUT/fit_nonone_L$L.log" 2>&1) || { stamp "fit FAILED"; exit 1; }
[ -d "$BUNDLE" ] || (cd "$ROOT/steering" && $PY bundle.py --fit "$FIT" --activations "$ACT" --methods caa \
    >> "$OUT/bundle.log" 2>&1) || { stamp "bundle FAILED"; exit 1; }
mkdir -p "$OUT/m/L$L"
ln -sfn "$BUNDLE" "$OUT/m/L$L/"
[ -f "$DRAWS/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
    --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer $L --site "$SITE" --out "draws/$ACT_NAME/" \
    >> "$OUT/draws.log" 2>&1) || { stamp "draws FAILED"; exit 1; }
[ -d "$BASE" ] || cp -r "$BASE_SRC" "$BASE"

# RO probe readout states ----------------------------------------------------------------------------------------------
stamp "RO states; $(minutes_left) min left"
[ -f "$OUT/states.npz" ] || (cd "$ROOT/evaluation" && PYTHONPATH=$ROOT/evaluation:$PYTHONPATH $PY -u ../jared/autoresearch/scratch/implied.py states \
    --t0-bank "$BANK" --nh-bank "$NH_BANK" --layers 8 16 --out "$OUT/states.npz") || stamp "RO FAILED"

baseline() {   # type
    stamp "$1: thinking-on baseline ($(wc -l < "$BANKS/$1/prompts.jsonl") prompts); $(minutes_left) min left"
    mkdir -p "$OUT/et/$1"
    [ -e "$OUT/et/$1/calibration.json" ] || cp "$BASE/calibration.json" "$OUT/et/$1/calibration.json"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u transfer_eval.py baseline --banks "$BANKS" \
        --types "$1" --t0-bank "$BANK" --t0-run "$ON_RUN" --t0-out "$BASE" --activations "$ACT" --methods "$OUT/m/L$L" \
        --draws "$DRAWS" --site "$SITE" --out "$OUT/et")
}
gen() {   # type arms...: gencheck on the type's bank, sources one rung along its phrase ladder
    local t=$1; shift
    stamp "$t: $*; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py items gencheck \
        --bank "$BANKS/$t" --run "$OUT/et/$t/run" --activations "$ACT" --fit-bank "$BANK" --methods "$OUT/m/L$L" \
        --draws "$DRAWS" --delta-basis "$DPC" --out "$OUT/et/$t" --site "$SITE" --write-span from_horizon \
        --patch-source ladder --replay-dtype float32 --tf32 --k 12 --replay-batch 8 --gen-greedy --gen-pairs 24 \
        --gen-batch 48 --gen-pair-offset 0 --gen-arms "$@") || stamp "$t gencheck FAILED or timed out"
}

# follow-up (STAGES=followup): the open noop again, after replay_eval stopped asking the noop for a patch source; and
# the newborn frame with a number (newborn_age), to tell the frame from the missing number in implied -----------------
if [ "${STAGES:-main}" = followup ]; then
    gen open none
    baseline newborn_age && gen newborn_age none || stamp "newborn_age baseline FAILED or timed out"
    stamp "EXIT=0; $(minutes_left) min left"
    exit 0
fi

# I, V implied and vague: does the phrase's last token carry the horizon, and in round 3's 4 directions? -------------
for t in implied vague; do
    baseline "$t" || { stamp "$t baseline FAILED or timed out"; continue; }
    gen "$t" patch:full@horizon patch:dpc4@horizon
done

# O open: behaviour only -----------------------------------------------------------------------------------------------
baseline open && gen open none || stamp "open baseline FAILED or timed out"   # "none": the noop only

# I2 implied: what is outside the 4 directions, and any 4 directions -------------------------------------------------------
gen implied patch:complement:dpc4@horizon
# shellcheck disable=SC2046   # one argument per null arm
gen implied $(nulls patch-null:k4 0 2 "@horizon")
stamp "EXIT=0; $(minutes_left) min left"
