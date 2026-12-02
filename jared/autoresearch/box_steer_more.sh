#!/usr/bin/env bash
# Extension of box_steer_overnight.sh (Jared's extra $4-5 "if results look good"), run after it under its own wrapper.
# Revised 13:40 box time, after phase B's first arms (thinking on, 24 pairs, offset 0): the full unit patch moves the
# regenerated answer as much as the text edit (meaning +6.3 vs +6.1); the k8 curve patch does not (+0.2, CI -0.8..1.3),
# the k4 one does (y -3.30 / -6.34 vs noop -4.75). So the driver was ended before its k8 patch-null batches (nulls
# cannot rank an arm that is ~0) and this runs, most important first:
#   1 thinking on, offset 0: 6 random 4-dim bases for the k4 curve patch
#   2 thinking on, held out (offset 1, 24 pairs no earlier arm saw; offset 0 chose k4): text, full, the k4 curve
#     patch and the k4 curve steering (1 decade along the curve)
#   3 thinking on, offset 0: the steering arms (the driver ran patches only): the k4 and k8 curve, caa
#   4 thinking off: more nulls for the curve arms (24 random 4-dim bases; 36 shuffled-label refits for both curves;
#     earlier rows are reused, same arm names); then the eval-type transfer with the k4 curve (the driver's phase C
#     ran k8, which failed its gate), reusing phase C's baseline runs and items; caa and the text edit are phase C's
#   5 as time allows: the held-out set's 6 k4 null bases, then caa's 6 covariance push nulls at offset 0
# Usage (in tmux, bash -l): box_steer_more.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
BANK=$ROOT/prompt_bank/data/t0_s0
RUN=Qwen3-8B__t0_s0__think
ON_RUN=$ROOT/prompt_bank/runs/$RUN
OFF_RUN=$ROOT/prompt_bank/runs/Qwen3-8B__t0_s0__nothink
ACT=$ROOT/steering/activations/${RUN}__horizon
DRAWS=$ROOT/evaluation/draws/${RUN}__horizon/Qwen3-8B/L16_horizon_last
BANKS=$ROOT/jared/autoresearch/evaltype_banks
TYPES="city_values public_health coding_agent sycophancy_lean role_fund_manager distractor_temporal"
OUT=/workspace/results/steer
SITE=horizon_last
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
nulls() { for i in $(seq "$2" "$3"); do printf '%s[%d] ' "$1" "$i"; done; }
replay() {   # out-dir methods-dir run-dir k stages... [extra args]
    local out=$1 methods=$2 run=$3 k=$4; shift 4
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py "$@" \
        --bank "$BANK" --run "$run" --activations "$ACT" --methods "$methods" --draws "$DRAWS" --out "$out" \
        --site "$SITE" --write-span from_horizon --patch-source unit --replay-dtype float32 --tf32 --k "$k")
}
gen() {   # out-dir methods-dir pair-offset arms...
    local out=$1 methods=$2 off=$3; shift 3
    stamp "on $(basename "$out") offset $off: $*; $(minutes_left) min left"
    replay "$out" "$methods" "$ON_RUN" 12 items calibrate gencheck --extraction-index "$ACT/index.jsonl" \
        --replay-batch 8 --gen-greedy --gen-pairs 24 --gen-batch 48 --gen-pair-offset "$off" --gen-arms "$@" \
        || stamp "on $(basename "$out") offset $off FAILED or timed out"
}
share_on() {   # dir: a thinking-on dir sharing on/k8's items and calibration (its own noop: another pair set)
    mkdir -p "$1/gencheck"
    for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json; do
        [ -e "$OUT/on/k8/$f" ] && ln -sfn "$OUT/on/k8/$f" "$1/$f"
    done
}

stamp "extension start; $(minutes_left) min left"
# 1 -------------------------------------------------------------------------------------------------------------------
# shellcheck disable=SC2046   # one argument per null arm
gen "$OUT/on/k4" "$OUT/m4" 0 $(nulls patch-null:k4 0 5)

# 2 -------------------------------------------------------------------------------------------------------------------
share_on "$OUT/on/k4_o1"
gen "$OUT/on/k4_o1" "$OUT/m4" 1 patch:text patch:full patch:curve-displace curve-displace

# 3 -------------------------------------------------------------------------------------------------------------------
gen "$OUT/on/k4" "$OUT/m4" 0 curve-displace
gen "$OUT/on/k8" "$OUT/m8" 0 curve-displace caa

# 4 -------------------------------------------------------------------------------------------------------------------
stamp "4 off/k4: 24 patch nulls, 36 shuffled refits"
replay "$OUT/off/k4" "$OUT/m4" "$OFF_RUN" 36 calibrate replay --replay-batch 32 --patch --patch-k 24 \
    --arms patch:curve-displace patch-null:k4 curve-displace in_span shuffled:curve-displace || stamp "4 off/k4 FAILED"
stamp "4 off/k8: 36 shuffled refits"
replay "$OUT/off/k8" "$OUT/m8" "$OFF_RUN" 36 calibrate replay --replay-batch 32 --patch --patch-k 12 \
    --arms patch:curve-displace patch-null:k8 curve-displace shuffled:curve-displace || stamp "4 off/k8 FAILED"
for k in 8 4; do
    (cd "$ROOT/evaluation" && $PY analyze.py --out "$OUT/off/k$k" --boot 1000 > "$OUT/off/analyze_k${k}_more.log" 2>&1) \
        || stamp "analyze off/k$k FAILED"
done
mkdir -p "$OUT/sets_k4"
for t in $TYPES; do
    dst=$OUT/transfer_k4/$t/$t
    mkdir -p "$dst"
    for f in run items.jsonl skipped.jsonl; do
        [ -e "$OUT/transfer/$t/$t/$f" ] && [ ! -e "$dst/$f" ] && cp -r "$OUT/transfer/$t/$t/$f" "$dst/"
    done
    printf '%s\n' \
        "{\"description\": \"overnight 2026-11-29: curve k4 steering and subspace patch on $t, thinking off\"," \
        " \"types\": {\"$t\": \"k4 curve passed the T0 gate\"}, \"regimes\": [\"near_only\", \"both\"]," \
        " \"variants\": [\"base\", \"swap\"], \"rows_per_type\": 100, \"k\": 12," \
        " \"arms\": [\"curve-displace\", \"in_span\", \"shuffled:curve-displace\", \"patch:curve-displace\", \"patch-null:k4\"]}" \
        > "$OUT/sets_k4/$t.json"
    stamp "4 transfer k4 $t; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u transfer_eval.py baseline items replay report \
        --banks "$BANKS" --set "$OUT/sets_k4/$t.json" --t0-bank "$BANK" --t0-run "$OFF_RUN" --t0-out "$OUT/off/k4" \
        --activations "$ACT" --methods "$OUT/m4" --draws "$DRAWS" --out "$OUT/transfer_k4" --site "$SITE" \
        --write-span from_horizon --patch --patch-k 12 --patch-source unit --replay-batch 32 --tf32) \
        || stamp "4 transfer k4 $t FAILED or timed out"
done

# 5 -------------------------------------------------------------------------------------------------------------------
# shellcheck disable=SC2046
gen "$OUT/on/k4_o1" "$OUT/m4" 1 $(nulls patch-null:k4 0 5)
# shellcheck disable=SC2046
gen "$OUT/on/k8" "$OUT/m8" 0 $(nulls covariance 0 5)
stamp "EXIT=0; $(minutes_left) min left"
