#!/usr/bin/env bash
# Thinking on: steering that survives the reasoning (SPEC_think_steer.md). Qwen3-8B, T0, greedy regenerated
# reasoning, unit-rung sources. Stages, most important first (a deadline cuts the last):
#   0 setup  extract L8/16/24/32 at the horizon; k8 and k4 curve + caa fits per layer; draws; the no-horizon twins'
#            thinking-on baseline (48 prompts = T0 offset-0 pairs minus their CONSTRAINT line)
#   S        T0, L16, offsets 0 and 1: curve k4, caa (k4 dir) and curve k8 (k8 dir) @from_horizon_on
#   T        twins, L16: curve k4 and caa @after_options_on and @after_options (the options' delays never edited)
#   N        offset 0 / twins: 6 nulls for at most two arms whose CI is above 0 on all and on natural traces
#            (shuffled-label refits for a curve, covariance directions for caa; same span)
#   M        T0 offset 0, L16: patch:full, patch:full@horizon (the unit token alone), patch:complement:curve-displace
#   L        T0 offset 0, L8 / L24 / L32: patch:full, patch:curve-displace (k4), curve k4 @from_horizon_on
# Usage (in tmux, bash -l, under box_genpatch_job.sh): box_think_steer.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
MODEL=Qwen/Qwen3-8B
RUN=Qwen3-8B__t0_s0__think
BANK=$ROOT/prompt_bank/data/t0_s0
ON_RUN=$ROOT/prompt_bank/runs/$RUN
TW_BANK=$ROOT/prompt_bank/data/t0_s0_nohorizon
TW_RUN=$ROOT/prompt_bank/runs/Qwen3-8B__t0_s0_nohorizon__think
SPLIT=$BANK/splits/reserved_horizons.jsonl
ACT_NAME=${RUN}__horizon
ACT=$ROOT/steering/activations/$ACT_NAME
FITS=$ROOT/steering/fits/$ACT_NAME
METHODS=$ROOT/steering/methods/Qwen3-8B
CAL=$ROOT/jared/autoresearch/inputs/calibration_qwen3-8b_L16_from_horizon.json   # 2026-11-29 thinking-off, L16
OUT=/workspace/results/think
SITE=horizon_last
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
bundle_of() { echo "$METHODS/${1}__${ACT_NAME}__${2}__L$(printf %02d "$3")_$SITE"; }   # method fit-name layer
fit_of() { echo "$FITS/$1/L$(printf %02d "$2")_$SITE"; }   # fit-name layer (fit.py and bundle.py pad to 2 digits)
draws_of() { echo "$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L${1}_$SITE"; }   # shared_draws.py does not pad
nulls() { for i in $(seq "$2" "$3"); do printf '%s[%d]%s ' "$1" "$i" "$4"; done; }   # prefix first last @span
share() {   # from-dir to-dir: T0 items, calibration and the noop of the same pair set
    mkdir -p "$2/gencheck"
    for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json; do
        [ -e "$1/$f" ] && ln -sfn "$1/$f" "$2/$f"
    done
    [ -e "$1/gencheck/none.jsonl" ] && ln -sfn "$1/gencheck/none.jsonl" "$2/gencheck/none.jsonl"
}

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M'), $(minutes_left) min left"

# 0 setup ------------------------------------------------------------------------------------------------------------
if [ ! -f "$ACT/extract.json" ]; then
    stamp "download and extract L8/16/24/32"
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" || { stamp "download FAILED"; exit 1; }
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$BANK" --run "$ON_RUN" --layers 8 16 24 32 --split all --out "$ACT") \
        || { stamp "extract FAILED"; exit 1; }
fi
stamp "fits, bundles and draws"
for L in 16 8 24 32; do
    for spec in "nonone 8 caa curve-displace" "nonone_k4 4 curve-displace"; do
        set -- $spec
        name=$1 k=$2; shift 2
        [ -f "$(fit_of "$name" "$L")/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" \
            --bank "$BANK" --layer "$L" --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name "$name" \
            --components "$k" > "$OUT/fit_${name}_L$L.log" 2>&1) || { stamp "fit $name L$L FAILED"; exit 1; }
        for m in "$@"; do
            [ -d "$(bundle_of "$m" "$name" "$L")" ] || (cd "$ROOT/steering" && $PY bundle.py \
                --fit "$(fit_of "$name" "$L")" --activations "$ACT" --methods "$m" >> "$OUT/bundle.log" 2>&1) \
                || { stamp "bundle $name $m L$L FAILED"; exit 1; }
        done
    done
    for k in 4 8; do
        [ "$k" = 8 ] && [ "$L" != 16 ] && continue                       # the k8 curve runs at L16 only
        name=$([ $k = 8 ] && echo nonone || echo nonone_k4)
        got=$($PY -c "import sys; sys.path.insert(0, '$ROOT/evaluation'); import patching; from steer.methods import load
print(len(patching.method_basis(load(sys.argv[1]))))" "$(bundle_of curve-displace $name "$L")")
        [ "$got" = "$k" ] || { stamp "curve bundle $name L$L has k = $got, not $k"; exit 1; }
        mkdir -p "$OUT/m/L${L}_k$k"
        ln -sfn "$(bundle_of curve-displace $name "$L")" "$OUT/m/L${L}_k$k/"
        ln -sfn "$(bundle_of caa nonone "$L")" "$OUT/m/L${L}_k$k/"       # the nulls' strength unit and the layer
    done
    [ -f "$(draws_of "$L")/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
        --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer "$L" --site "$SITE" --out "draws/$ACT_NAME/" \
        >> "$OUT/draws.log" 2>&1) || { stamp "draws L$L FAILED"; exit 1; }
done
if [ ! -f "$TW_RUN/responses.jsonl" ] || ! grep -q finished_utc "$TW_RUN/run.json" 2>/dev/null; then
    stamp "no-horizon twins: thinking-on baseline (48 prompts)"
    (cd "$ROOT/prompt_bank" && $PY -u baseline.py --bank "$TW_BANK" --model "$MODEL" --out "$TW_RUN" \
        --max-new-tokens 4096 --batch-size 48) || { stamp "twins baseline FAILED"; exit 1; }
fi

gen() {   # out-dir layer k pair-offset bank(t0|tw) arms...
    local out=$1 L=$2 k=$3 off=$4 kind=$5; shift 5
    local bank=$BANK run=$ON_RUN extra=(--extraction-index "$ACT/index.jsonl")
    [ "$kind" = tw ] && { bank=$TW_BANK; run=$TW_RUN; extra=(--keep-no-horizon --fit-bank "$BANK"); }
    mkdir -p "$out"
    [ -e "$out/calibration.json" ] || cp "$CAL" "$out/calibration.json"
    stamp "$(basename "$out") offset $off: $*; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py items calibrate gencheck \
        --bank "$bank" --run "$run" --activations "$ACT" --methods "$OUT/m/L${L}_k$k" --draws "$(draws_of "$L")" \
        --out "$out" --site "$SITE" --write-span from_horizon --patch-source unit --replay-dtype float32 --tf32 --k 12 \
        --replay-batch 8 --gen-greedy --gen-pairs 24 --gen-batch 48 --gen-pair-offset "$off" "${extra[@]}" \
        --gen-arms "$@") || stamp "$(basename "$out") offset $off FAILED or timed out"
}
ON=$OUT/on

# S steering through the reasoning, T0 ---------------------------------------------------------------------------------
for off in 0 1; do
    gen "$ON/L16_k4_o$off" 16 4 "$off" t0 curve-displace@from_horizon_on caa@from_horizon_on
    share "$ON/L16_k4_o$off" "$ON/L16_k8_o$off"
    gen "$ON/L16_k8_o$off" 16 8 "$off" t0 curve-displace@from_horizon_on
done

# T no-horizon twins -------------------------------------------------------------------------------------------------
gen "$OUT/tw/L16_k4" 16 4 0 tw curve-displace@after_options_on caa@after_options_on curve-displace@after_options \
    caa@after_options
stamp "twins: $(grep -c . "$OUT/tw/L16_k4/items.jsonl" 2>/dev/null || echo 0) readable items"

# N nulls for at most two arms whose CI clears 0 on all and on natural traces ----------------------------------------
gate() {   # out-dir arm -> "pass ..." / "fail ...": bootstrap CIs on this arm and the noop only
    (cd "$ROOT/evaluation" && $PY - "$1" "$2" <<'EOF'
import shutil, sys, tempfile
from pathlib import Path
import analyze, replay_eval as rv
out, arm = Path(sys.argv[1]), sys.argv[2]
tmp = Path(tempfile.mkdtemp()) / "gencheck"
tmp.mkdir()
for name in ("none", f"{arm}+", f"{arm}-"):
    if not (out / "gencheck" / f"{name}.jsonl").exists():
        print(f"fail | {name} missing"); sys.exit(0)
    shutil.copy(out / "gencheck" / f"{name}.jsonl", tmp / f"{name}.jsonl")
items = rv.load_items(out, "verification")
ok, msg = True, []
for natural in (False, True):
    r = analyze.gencheck_results(tmp.parent, items, boot=1000, natural_only=natural)["arms"][arm]
    lo, hi = r["ci"]["meaning"]
    ok &= lo > 0
    msg.append(f"{'natural' if natural else 'all'} {r['meaning']:+.2f} [{lo:+.2f}, {hi:+.2f}] n {r['n_items']}")
print(("pass" if ok else "fail") + " | " + "; ".join(msg))
EOF
    )
}
ran=0
for cand in "$ON/L16_k4_o0 4 t0 curve-displace @from_horizon_on" "$ON/L16_k4_o0 4 t0 caa @from_horizon_on" \
            "$OUT/tw/L16_k4 4 tw curve-displace @after_options_on" "$OUT/tw/L16_k4 4 tw caa @after_options_on" \
            "$ON/L16_k8_o0 8 t0 curve-displace @from_horizon_on" "$OUT/tw/L16_k4 4 tw curve-displace @after_options" \
            "$OUT/tw/L16_k4 4 tw caa @after_options"; do
    set -- $cand
    dir=$1 k=$2 kind=$3 method=$4 span=$5
    verdict=$(gate "$dir" "$method$span" 2>> "$OUT/gate.log")
    stamp "gate $(basename "$dir") $method$span: $verdict"
    [ "${verdict%% *}" = pass ] && [ "$ran" -lt 2 ] || continue
    null=$([ "$method" = caa ] && echo covariance || echo "shuffled:$method")
    # shellcheck disable=SC2046   # one argument per null arm
    gen "$dir" 16 "$k" 0 "$kind" $(nulls "$null" 0 5 "$span")
    ran=$((ran + 1))
done

# M where the reasoning reads the horizon from (L16) -------------------------------------------------------------------
gen "$ON/L16_k4_o0" 16 4 0 t0 patch:full patch:full@horizon patch:complement:curve-displace

# L layer sweep ------------------------------------------------------------------------------------------------------
for L in 8 24 32; do
    share "$ON/L16_k4_o0" "$ON/L${L}_k4_o0"
    gen "$ON/L${L}_k4_o0" "$L" 4 0 t0 patch:full patch:curve-displace curve-displace@from_horizon_on
done
stamp "EXIT=0; $(minutes_left) min left"
