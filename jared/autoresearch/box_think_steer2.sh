#!/usr/bin/env bash
# Thinking on, round 2 (SPEC_think_steer2.md). Qwen3-8B, T0 verification offset 0, L16, greedy regenerated reasoning,
# unit-rung sources. Stages in order (Jared: mechanism first; a deadline cuts the last):
#   0 setup  extract L16 at the horizon; k4 curve + caa fits; draws; offset-0 items, calibration and noop from box th
#   M        patch:full@horizon, patch:complement:curve-displace
#   W        curve k4 and caa @from_horizon_on at 1/4 and 1/2 strength (one out dir per strength: the arm name has no x)
#   E        curve k4 and caa at full strength @from_horizon_on:64 and :256 (prompt + first N generated tokens)
#   N        6 nulls for at most two W/E arms whose CI is above 0 on all and on natural traces
# Usage (in tmux, bash -l, under box_genpatch_job.sh): box_think_steer2.sh <deadline unix time>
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
OUT=/workspace/results/think2
BASE=$OUT/base
MD=$OUT/m/L16_k4
DRAWS=$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L16_horizon_last
SITE=horizon_last
X_CURVE=1.0 X_CAA=0.2                                       # the calibrated strengths (box th calibration.json)
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
bundle_of() { echo "$METHODS/${1}__${ACT_NAME}__${2}__L16_$SITE"; }   # method fit-name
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
    stamp "download and extract L16"
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')" || { stamp "download FAILED"; exit 1; }
    (cd "$ROOT/steering" && $PY -u extract.py --bank "$BANK" --run "$ON_RUN" --layers 16 --split all --out "$ACT") \
        || { stamp "extract FAILED"; exit 1; }
fi
stamp "fits, bundles and draws"
for spec in "nonone 8 caa" "nonone_k4 4 curve-displace"; do
    set -- $spec
    name=$1 k=$2 m=$3
    fit=$FITS/$name/L16_$SITE
    [ -f "$fit/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$BANK" --layer 16 \
        --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name "$name" --components "$k" \
        > "$OUT/fit_${name}.log" 2>&1) || { stamp "fit $name FAILED"; exit 1; }
    [ -d "$(bundle_of "$m" "$name")" ] || (cd "$ROOT/steering" && $PY bundle.py --fit "$fit" --activations "$ACT" \
        --methods "$m" >> "$OUT/bundle.log" 2>&1) || { stamp "bundle $name $m FAILED"; exit 1; }
done
got=$($PY -c "import sys; sys.path.insert(0, '$ROOT/evaluation'); import patching; from steer.methods import load
print(len(patching.method_basis(load(sys.argv[1]))))" "$(bundle_of curve-displace nonone_k4)")
[ "$got" = 4 ] || { stamp "curve bundle has k = $got, not 4"; exit 1; }
mkdir -p "$MD"
ln -sfn "$(bundle_of curve-displace nonone_k4)" "$MD/"
ln -sfn "$(bundle_of caa nonone)" "$MD/"
[ -f "$DRAWS/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
    --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer 16 --site "$SITE" --out "draws/$ACT_NAME/" \
    >> "$OUT/draws.log" 2>&1) || { stamp "draws FAILED"; exit 1; }
[ -d "$BASE" ] || cp -r "$BASE_SRC" "$BASE"

gen() {   # out-dir arms...
    local out=$1; shift
    share "$out"
    stamp "$(basename "$out"): $*; $(minutes_left) min left"
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py items calibrate gencheck \
        --bank "$BANK" --run "$ON_RUN" --activations "$ACT" --extraction-index "$ACT/index.jsonl" --methods "$MD" \
        --draws "$DRAWS" --out "$out" --site "$SITE" --write-span from_horizon --patch-source unit \
        --replay-dtype float32 --tf32 --k 12 --replay-batch 8 --gen-greedy --gen-pairs 24 --gen-batch 48 \
        --gen-pair-offset 0 --gen-arms "$@") || stamp "$(basename "$out") FAILED or timed out"
}

# M mechanism ----------------------------------------------------------------------------------------------------------
gen "$OUT/M" patch:full@horizon patch:complement:curve-displace

# W weaker steers through the whole reasoning ------------------------------------------------------------------------
for frac in 0.25 0.5; do
    xc=$(awk "BEGIN {print $frac * $X_CURVE}") xa=$(awk "BEGIN {print $frac * $X_CAA}")
    gen "$OUT/W$frac" "curve-displace@from_horizon_on=$xc" "caa@from_horizon_on=$xa"
done

# E full strength, early reasoning only --------------------------------------------------------------------------------
for n in 64 256; do
    gen "$OUT/E$n" "curve-displace@from_horizon_on:$n" "caa@from_horizon_on:$n"
done

# N nulls for at most two arms whose CI clears 0 on all and on natural traces ------------------------------------------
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
    tag = "natural" if natural else "all"
    ci = (r.get("ci") or {}).get("meaning")
    if ci is None:                       # no items left (every trace forced) or too few for an interval
        ok = False
        msg.append(f"{tag} no CI, n {r['n_items']}")
        continue
    ok &= ci[0] > 0
    msg.append(f"{tag} {r['meaning']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] n {r['n_items']}")
print(("pass" if ok else "fail") + " | " + "; ".join(msg))
EOF
    )
}
ran=0
for cand in "W0.25 curve-displace @from_horizon_on =0.25" "W0.25 caa @from_horizon_on =0.05" \
            "W0.5 curve-displace @from_horizon_on =0.5" "W0.5 caa @from_horizon_on =0.1" \
            "E64 curve-displace @from_horizon_on:64 -" "E64 caa @from_horizon_on:64 -" \
            "E256 curve-displace @from_horizon_on:256 -" "E256 caa @from_horizon_on:256 -"; do
    set -- $cand
    dir=$OUT/$1 method=$2 span=$3 x=$4
    [ "$x" = - ] && x=""
    verdict=$(gate "$dir" "$method$span" 2>> "$OUT/gate.log")
    stamp "gate $1 $method$span$x: $verdict"
    [ "${verdict%% *}" = pass ] && [ "$ran" -lt 2 ] || continue
    null=$([ "$method" = caa ] && echo covariance || echo "shuffled:$method")
    # shellcheck disable=SC2046   # one argument per null arm
    gen "$dir" $(nulls "$null" 0 5 "$span$x")
    ran=$((ran + 1))
done
stamp "EXIT=0; $(minutes_left) min left"
