#!/usr/bin/env bash
# Overnight 2026-11-29: does steering along the horizon curve (k = 8 and k = 4, L16, horizon_last) move Qwen3-8B's
# choice above noise on the T0 bank? Spec: SPEC_steer_overnight.md. Every source horizon is the unit one rung up or
# down ("7 years" -> "7 decades" / "7 months", --patch-source unit), so source and target have the same tokens except
# the unit, and a full patch covers every token that differs (the 2026-11-29 morning report: the x10 sources left the
# digit tokens unpatched, which the regenerated reasoning could still read).
#   0 setup     extract L16 from the thinking-on run; fits k8 (caa + curve-displace bundles) and k4 (curve-displace);
#               shared draws; the thinking-off baseline (prompt_bank/baseline.py --no-thinking, 700 prompts)
#   A off       thinking off, replay (the answer follows "I choose:" directly, so replay reads the generated decision):
#               every verification item; the pipeline's steering arms and nulls (curve-displace vs in_span and
#               shuffled refits, caa vs isotropic / covariance / real_diff, K = 12) and the patch arms (text, full,
#               curve subspace vs 12 random bases of its dimension), for k8 (off/k8) and k4 (off/k4)
#   gate        a curve arm (steering or subspace patch, either k) above every null family it is ranked against
#               (stat > 0, prediction-interval p < 0.05): only then C
#   C transfer  thinking off, transfer_eval.py on six plain-text eval types (100 rows each, base + swap), same arms
#   B on        thinking on, gencheck (greedy regenerated reasoning, force-closed at the cap) on 24 pairs: text,
#               full, curve k8, curve k4, then 6 random bases each of k8 and k4
# Steps whose outputs exist are skipped (re-running resumes). Usage (in tmux, bash -l): box_steer_overnight.sh <deadline>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
MODEL=Qwen/Qwen3-8B
RUN=Qwen3-8B__t0_s0__think
BANK=$ROOT/prompt_bank/data/t0_s0
ON_RUN=$ROOT/prompt_bank/runs/$RUN
OFF_RUN=$ROOT/prompt_bank/runs/Qwen3-8B__t0_s0__nothink
SPLIT=$BANK/splits/reserved_horizons.jsonl
ACT_NAME=${RUN}__horizon
ACT=$ROOT/steering/activations/$ACT_NAME
FITS=$ROOT/steering/fits/$ACT_NAME
METHODS=$ROOT/steering/methods/Qwen3-8B
DRAWS=$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L16_horizon_last
BANKS=$ROOT/jared/autoresearch/evaltype_banks
TYPES="city_values public_health coding_agent sycophancy_lean role_fund_manager distractor_temporal"
OUT=/workspace/results/steer
SITE=horizon_last
K=12                                             # nulls per family (rank p floor 1/13; the PI p goes lower)
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
bundle_of() { echo "$METHODS/${1}__${ACT_NAME}__${2}__L16_$SITE"; }    # method fit-name
nulls() { for i in $(seq "$2" "$3"); do printf '%s[%d] ' "$1" "$i"; done; }   # prefix first last
link_shared() {   # from-dir to-dir: the items, calibration and checks a second sweep dir reuses
    mkdir -p "$2"
    for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json; do
        [ -e "$1/$f" ] && ln -sfn "$1/$f" "$2/$f"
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
fit_bundle() {   # fit-name components methods...
    local name=$1 k=$2; shift 2
    [ -f "$FITS/$name/L16_$SITE/fit.json" ] || (cd "$ROOT/steering" && $PY fit.py --activations "$ACT" --bank "$BANK" \
        --layer 16 --site "$SITE" --uids "$SPLIT" --uids-role fit --no-include-none --name "$name" --components "$k" \
        > "$OUT/fit_$name.log" 2>&1) || { stamp "fit $name FAILED"; exit 1; }
    for m in "$@"; do
        [ -d "$(bundle_of "$m" "$name")" ] || (cd "$ROOT/steering" && $PY bundle.py --fit "$FITS/$name/L16_$SITE" \
            --activations "$ACT" --methods "$m" >> "$OUT/bundle.log" 2>&1) || { stamp "bundle $name $m FAILED"; exit 1; }
    done
}
stamp "fits and bundles"
fit_bundle nonone 8 caa curve-displace
fit_bundle nonone_k4 4 curve-displace
for k in 8 4; do
    name=$([ $k = 8 ] && echo nonone || echo nonone_k4)
    got=$($PY -c "import sys; sys.path.insert(0, '$ROOT/evaluation'); import patching; from steer.methods import load
print(len(patching.method_basis(load(sys.argv[1]))))" "$(bundle_of curve-displace $name)")
    [ "$got" = "$k" ] || { stamp "curve bundle $name has k = $got, not $k"; exit 1; }
    mkdir -p "$OUT/m$k"
    ln -sfn "$(bundle_of curve-displace $name)" "$OUT/m$k/"
    ln -sfn "$(bundle_of caa nonone)" "$OUT/m$k/"        # the nulls' strength unit and transfer_eval's layer
done
[ -f "$DRAWS/SHA256SUMS" ] || (cd "$ROOT/evaluation" && $PY shared_draws.py make --activations "$ACT" \
    --bank "$BANK/prompts.jsonl" --model "$MODEL" --layer 16 --site "$SITE" --out "draws/$ACT_NAME/" \
    >> "$OUT/draws.log" 2>&1) || { stamp "draws FAILED"; exit 1; }
if [ ! -f "$OFF_RUN/responses.jsonl" ] || ! grep -q finished_utc "$OFF_RUN/run.json" 2>/dev/null; then
    stamp "thinking-off baseline (700 prompts)"
    (cd "$ROOT/prompt_bank" && $PY -u baseline.py --bank "$BANK" --model "$MODEL" --out "$OFF_RUN" --no-thinking \
        --max-new-tokens 256 --batch-size 32) || { stamp "thinking-off baseline FAILED"; exit 1; }
fi

replay() {   # out-dir methods-dir run-dir stages... [extra args]
    local out=$1 methods=$2 run=$3; shift 3
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py "$@" \
        --bank "$BANK" --run "$run" --activations "$ACT" --methods "$methods" --draws "$DRAWS" --out "$out" \
        --site "$SITE" --write-span from_horizon --patch-source unit --replay-dtype float32 --tf32 --k "$K")
}

# A thinking off, replay ---------------------------------------------------------------------------------------------
stamp "A off/k8: items calibrate replay (all arms); $(minutes_left) min left"
replay "$OUT/off/k8" "$OUT/m8" "$OFF_RUN" items calibrate replay --replay-batch 32 --patch --patch-k "$K" \
    || stamp "A off/k8 FAILED or timed out"
N_VER=$($PY -c "import json,sys; print(sum(json.loads(l)['split'] == 'verification' for l in open(sys.argv[1])))" \
    "$OUT/off/k8/items.jsonl" 2>/dev/null || echo 0)
stamp "thinking-off readable verification items: $N_VER"
if [ -f "$OUT/off/k8/calibration.json" ]; then
    link_shared "$OUT/off/k8" "$OUT/off/k4"
    stamp "A off/k4: curve arms; $(minutes_left) min left"
    replay "$OUT/off/k4" "$OUT/m4" "$OFF_RUN" calibrate replay --replay-batch 32 --patch --patch-k "$K" \
        --arms patch:curve-displace patch-null:k4 curve-displace in_span shuffled:curve-displace \
        || stamp "A off/k4 FAILED or timed out"
fi
GATE=fail
for k in 8 4; do
    [ -f "$OUT/off/k$k/arms/_none.npz" ] || continue
    (cd "$ROOT/evaluation" && $PY analyze.py --out "$OUT/off/k$k" --boot 1000 > "$OUT/off/analyze_k$k.log" 2>&1) \
        || { stamp "analyze off/k$k FAILED"; continue; }
    verdict=$($PY - "$OUT/off/k$k/report.json" <<'EOF'
import json, sys
comps = json.load(open(sys.argv[1]))["comparisons"]
lines, ok = [], False
for arm in ("curve-displace", "patch:curve-displace"):
    fams = comps.get(arm, {})
    if not fams:
        continue
    m = {f: st["meaning"] for f, st in fams.items() if "meaning" in st}
    above = bool(m) and all(c.get("stat", 0) > 0 and c.get("p_pi", 1) < 0.05 for c in m.values())
    ok |= above
    lines.append(f"{arm}: " + ", ".join(f"{f} {c.get('stat', float('nan')):+.2f} p_pi {c.get('p_pi', float('nan')):.3f}"
                                         for f, c in m.items()) + (" ABOVE" if above else ""))
print(("pass" if ok else "fail") + " | " + " ; ".join(lines))
EOF
)
    stamp "gate k$k: $verdict"
    [ "${verdict%% *}" = pass ] && GATE=pass
done

# C transfer to the eval types, thinking off (only if a curve arm beat its nulls) --------------------------------------
if [ "$GATE" = pass ]; then
    mkdir -p "$OUT/sets"
    for t in $TYPES; do
        [ -f "$OUT/transfer/$t/$t/arms.jsonl" ] && grep -q '"patch-null' "$OUT/transfer/$t/$t/arms.jsonl" \
            && [ -f "$OUT/transfer/$t/transfer_report.json" ] && continue
        cat > "$OUT/sets/$t.json" <<EOF
{"description": "overnight 2026-11-29: curve k8 steering and subspace patch on $t, thinking off",
 "types": {"$t": "E20 donor patch moved it"}, "regimes": ["near_only", "both"], "variants": ["base", "swap"],
 "rows_per_type": 100, "k": $K,
 "arms": ["curve-displace", "in_span", "shuffled:curve-displace", "caa", "covariance", "patch:text", "patch:full",
          "patch:curve-displace", "patch-null:k8"]}
EOF
        stamp "C transfer $t; $(minutes_left) min left"
        (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u transfer_eval.py baseline items replay report \
            --banks "$BANKS" --set "$OUT/sets/$t.json" --t0-bank "$BANK" --t0-run "$OFF_RUN" --t0-out "$OUT/off/k8" \
            --activations "$ACT" --methods "$OUT/m8" --draws "$DRAWS" --out "$OUT/transfer" --site "$SITE" \
            --write-span from_horizon --patch --patch-k "$K" --patch-source unit --replay-batch 32 --tf32) \
            || stamp "C transfer $t FAILED or timed out"
    done
else
    stamp "C skipped: no curve arm above its nulls with thinking off"
fi

# B thinking on, regenerated reasoning --------------------------------------------------------------------------------
ON8=$OUT/on/k8
ON4=$OUT/on/k4
gen() {   # out-dir methods-dir arms...
    local out=$1 methods=$2; shift 2
    stamp "B $(basename "$out") generate: $*; $(minutes_left) min left"
    replay "$out" "$methods" "$ON_RUN" items calibrate gencheck --extraction-index "$ACT/index.jsonl" --replay-batch 8 \
        --gen-greedy --gen-pairs 24 --gen-batch 48 --gen-arms "$@" || stamp "B $(basename "$out") FAILED or timed out"
}
mkdir -p "$ON8"
# the patch arms run at x = 1 and never read the calibrated strengths, so the thinking-off calibration stands in for
# a thinking-on one (which would replay CAA over long reasoning for ~15 min); same write span, as the stage checks
[ -f "$ON8/calibration.json" ] || cp "$OUT/off/k8/calibration.json" "$ON8/" 2>/dev/null || true
gen "$ON8" "$OUT/m8" patch:text patch:full patch:curve-displace
link_shared "$ON8" "$ON4"
mkdir -p "$ON4/gencheck"
[ -e "$ON8/gencheck/none.jsonl" ] && ln -sfn "$ON8/gencheck/none.jsonl" "$ON4/gencheck/none.jsonl"
gen "$ON4" "$OUT/m4" patch:curve-displace
# shellcheck disable=SC2046   # one argument per null arm
gen "$ON8" "$OUT/m8" $(nulls patch-null:k8 0 2)
# shellcheck disable=SC2046
gen "$ON4" "$OUT/m4" $(nulls patch-null:k4 0 2)
# shellcheck disable=SC2046
gen "$ON8" "$OUT/m8" $(nulls patch-null:k8 3 5)
# shellcheck disable=SC2046
gen "$ON4" "$OUT/m4" $(nulls patch-null:k4 3 5)
stamp "EXIT=0; $(minutes_left) min left"
