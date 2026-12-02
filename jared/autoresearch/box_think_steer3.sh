#!/usr/bin/env bash
# Thinking on, round 3 (SPEC_think_steer3.md). Qwen3-8B, greedy regenerated reasoning, unit-rung sources, T0
# verification offset 0 (24 pairs) unless noted. Stages in order (the GPU deadline cuts the last):
#   0 setup  extract L8/16/24 at the horizon; CAA fit + bundle per layer (the arms' layer and the nulls' strength);
#            draws per layer; offset-0 items, calibration and noop from box th
#   R        L16: patch:dpc<k>@horizon, k = 2 4 8 16 (the top k directions of the patch's own changes on the CAA fit
#            prompts; the basis is computed by the first arm and saved to $DPC)
#   R2       k* = the smallest k whose odd y >= 70% of patch:full@horizon (else 16): patch:complement:dpc<k*>@horizon
#            and 3 covariance-matched random k*-dim bases
#   S        patch:meandelta@horizon (the patch's mean change, added at the unit token)
#   L        patch:full@horizon at L8 and L24
#   X        eval-type transfer (city_values, public_health, coding_agent): the complete base/swap pairs with split
#            set to verification, a thinking-on baseline, then the noop, patch:full@horizon and patch:dpc<k*>@horizon
#   N        6 covariance nulls for caa@from_horizon_on:64 (the real arm ran on box t2, same items and noop)
# Usage (in tmux, bash -l, under box_genpatch_job.sh): box_think_steer3.sh <deadline unix time>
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
BASE_SRC=$ROOT/jared/autoresearch/scratch/think_th_o0      # box th's offset-0 items, calibration and noop traces
ET_SRC=$ROOT/jared/autoresearch/evaltype_banks
OUT=/workspace/results/think3
BASE=$OUT/base
DPC=$OUT/delta_basis_L16.npz
SITE=horizon_last
FULL_AT_HORIZON=4.48                                        # patch:full@horizon odd y, L16 (REPORT_2026-11-30b)
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
bundle_of() { echo "$METHODS/${1}__${ACT_NAME}__${2}__L$(printf %02d "$3")_$SITE"; }   # method fit-name layer
fit_of() { echo "$FITS/$1/L$(printf %02d "$2")_$SITE"; }   # fit-name layer (fit.py and bundle.py pad to 2 digits)
draws_of() { echo "$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L${1}_$SITE"; }   # shared_draws.py does not pad
nulls() { for i in $(seq "$2" "$3"); do printf '%s[%d]%s ' "$1" "$i" "$4"; done; }   # prefix first last suffix
share() {   # to-dir: the base items, calibration and noop
    mkdir -p "$1/gencheck/traces"
    for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json gencheck/none.jsonl \
             gencheck/traces/none.s0.jsonl; do
        ln -sfn "$BASE/$f" "$1/$f"
    done
}

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M'), $(minutes_left) min left"

# 0 setup ------------------------------------------------------------------------------------------------------------
if [ ! -f "$ACT/extract.json" ]; then
    stamp "download and extract L8/16/24"
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" || { stamp "download FAILED"; exit 1; }
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$BANK" --run "$ON_RUN" --layers 8 16 24 --split all --out "$ACT") \
        || { stamp "extract FAILED"; exit 1; }
fi
stamp "fits, bundles and draws"
for L in 16 8 24; do
    [ -f "$(fit_of nonone "$L")/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$BANK" \
        --layer "$L" --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name nonone --components 8 \
        > "$OUT/fit_nonone_L$L.log" 2>&1) || { stamp "fit L$L FAILED"; exit 1; }
    [ -d "$(bundle_of caa nonone "$L")" ] || (cd "$ROOT/steering" && $PY bundle.py --fit "$(fit_of nonone "$L")" \
        --activations "$ACT" --methods caa >> "$OUT/bundle.log" 2>&1) || { stamp "bundle L$L FAILED"; exit 1; }
    mkdir -p "$OUT/m/L$L"
    ln -sfn "$(bundle_of caa nonone "$L")" "$OUT/m/L$L/"
    [ -f "$(draws_of "$L")/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
        --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer "$L" --site "$SITE" --out "draws/$ACT_NAME/" \
        >> "$OUT/draws.log" 2>&1) || { stamp "draws L$L FAILED"; exit 1; }
done
[ -d "$BASE" ] || cp -r "$BASE_SRC" "$BASE"

gen() {   # out-dir layer arms...: T0 offset 0
    local out=$1 L=$2; shift 2
    share "$out"
    stamp "$(basename "$out") L$L: $*; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py items calibrate gencheck \
        --bank "$BANK" --run "$ON_RUN" --activations "$ACT" --extraction-index "$ACT/index.jsonl" --methods "$OUT/m/L$L" \
        --draws "$(draws_of "$L")" --delta-basis "$OUT/delta_basis_L$L.npz" --out "$out" --site "$SITE" \
        --write-span from_horizon --patch-source unit --replay-dtype float32 --tf32 --k 12 --replay-batch 8 \
        --gen-greedy --gen-pairs 24 --gen-batch 48 --gen-pair-offset 0 --gen-arms "$@") \
        || stamp "$(basename "$out") L$L FAILED or timed out"
}

# R rank sweep -----------------------------------------------------------------------------------------------------
gen "$OUT/R" 16 patch:dpc2@horizon patch:dpc4@horizon patch:dpc8@horizon patch:dpc16@horizon

# R2 the chosen rank: what is outside it, and any k* dims ---------------------------------------------------------------
kstar=$(cd "$ROOT/evaluation" && $PY - "$OUT/R" "$FULL_AT_HORIZON" 2>> "$OUT/kstar.log" <<'EOF'
import sys
from pathlib import Path
import analyze, replay_eval as rv
out, full = Path(sys.argv[1]), float(sys.argv[2])
arms = analyze.gencheck_results(out, rv.load_items(out, "verification"))["arms"]
chosen = 16
for k in (16, 8, 4, 2):                  # the smallest k that reaches 70%
    m = arms.get(f"patch:dpc{k}@horizon", {}).get("meaning")
    print(f"dpc{k}: odd y {m}", file=sys.stderr)
    if m is not None and m >= 0.7 * full:
        chosen = k
print(chosen)
EOF
)
kstar=${kstar:-16}
stamp "k* = $kstar ($(tr '\n' ';' < "$OUT/kstar.log"))"
gen "$OUT/R" 16 "patch:complement:dpc$kstar@horizon" $(nulls "patch-null:k$kstar" 0 2 "@horizon")

# S the mean change as a fixed steer at the unit token ------------------------------------------------------------------
gen "$OUT/R" 16 patch:meandelta@horizon

# L the unit token alone at other layers --------------------------------------------------------------------------------
for L in 8 24; do
    gen "$OUT/L$L" "$L" patch:full@horizon
done

# X eval-type transfer, thinking on ----------------------------------------------------------------------------------
for t in city_values public_health coding_agent; do
    v=$OUT/banks/$t o=$OUT/et/$t
    mkdir -p "$v" "$o"
    # the complete base/swap pairs of the scored regimes, as verification items (gencheck reads that split)
    [ -s "$v/prompts.jsonl" ] || $PY - "$ET_SRC/$t/prompts.jsonl" > "$v/prompts.jsonl" <<'EOF'
import collections, json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
keep = [r for r in rows if r["regime"] in ("near_only", "both") and r["notes"]["variant"] in ("base", "swap")]
n = collections.Counter(r["pair_id"] for r in keep)
for r in keep:
    if n[r["pair_id"]] == 2:
        print(json.dumps({**r, "split": "verification"}))
EOF
    [ -e "$o/calibration.json" ] || cp "$BASE/calibration.json" "$o/calibration.json"
    stamp "X $t: thinking-on baseline ($(wc -l < "$v/prompts.jsonl") prompts); $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u transfer_eval.py baseline --banks "$OUT/banks" \
        --types "$t" --t0-bank "$BANK" --t0-run "$ON_RUN" --t0-out "$BASE" --activations "$ACT" --methods "$OUT/m/L16" \
        --draws "$(draws_of 16)" --site "$SITE" --out "$OUT/et") || { stamp "X $t baseline FAILED or timed out"; continue; }
    arms=(patch:full@horizon)
    [ -f "$DPC" ] && arms+=("patch:dpc$kstar@horizon")
    stamp "X $t: ${arms[*]}; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py items gencheck --bank "$v" \
        --run "$o/run" --activations "$ACT" --fit-bank "$BANK" --methods "$OUT/m/L16" --draws "$(draws_of 16)" \
        --delta-basis "$DPC" --out "$o" --site "$SITE" --write-span from_horizon --patch-source unit \
        --replay-dtype float32 --tf32 --k 12 --replay-batch 8 --gen-greedy --gen-pairs 24 --gen-batch 48 \
        --gen-pair-offset 0 --gen-arms "${arms[@]}") || stamp "X $t gencheck FAILED or timed out"
done

# N covariance nulls for caa@from_horizon_on:64 --------------------------------------------------------------------------
# shellcheck disable=SC2046   # one argument per null arm
gen "$OUT/N" 16 $(nulls covariance 0 5 "@from_horizon_on:64")
stamp "EXIT=0; $(minutes_left) min left"
