#!/usr/bin/env bash
# The pre-registered phrase push (jared/EvalsPreregPhraseSteer.md): box_think_steer5.sh's stages with K = 9 nulls and no
# gate. `trend` (scratch/trend_L16.npz) at the horizon's last token, L16, x = 1.0, both signs, prefill only, against
# covariance[0..8] at the same span and x. Qwen3-8B, thinking on, greedy regenerated reasoning, force-closed at the cap,
# fp32 scoring with tf32. T0's 76 verification pairs not in offset 0 (implied.py --pairs confirmatory), in the spec's
# cut order:
#   H1 implied (life events)   a new thinking-on baseline (for the items), then noop, trend, 9 nulls
#   H2 explicit (T0's numbers)  T0's run and items (box th's, every verification pair), then noop, trend, 9 nulls
#   H3 vague                   as H1
# A hypothesis starts only if its sign-runs (MIN_PER_BATCH minutes per generation batch) fit before the deadline;
# otherwise it and the ones after it are not run. After each, scratch/phrase_steer.py score writes
# $OUT/analysis.json and analysis.md.
# SMOKE=1: the same pipeline on 3 offset-0 (discovery) pairs, without the trend push (the spec spends those items):
# covariance[0] stands in for it against covariance[1..2] on H1, H2 runs its noop only; outputs in
# /workspace/results/phrase_smoke.
# Usage (in tmux, bash -l, under box_genpatch_job.sh): [SMOKE=1] box_phrase_steer.sh <deadline unix time>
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
SCRATCH=$ROOT/jared/autoresearch/scratch
BASE_SRC=$SCRATCH/think_th_o0          # box th's T0 items and calibration (its noop is offset 0's: not used)
COMMITTED_BANKS=$ROOT/jared/autoresearch/phrase_banks
TREND_SHA256=0a4ebd079ae8e22c55d36ccd4f16957ba4af365d02d3ffa3f8c2f24feb0a87fa
SITE=horizon_last
L=16
X=1.0
MAX_BATCH=${MAX_BATCH:-56}             # traces per generation batch (rounds 1-5 ran 48)
MIN_PER_BATCH=${MIN_PER_BATCH:-4.5}    # minutes per batch of one sign-run (rounds 4-5: 4.2 for 40-48 traces)
if [ -n "${SMOKE:-}" ]; then
    OUT=/workspace/results/phrase_smoke
    PUSH="covariance[0]"
    NULL_ROWS="1 2"
    HYPS="H1 H2"
else
    OUT=/workspace/results/phrase
    PUSH=trend
    NULL_ROWS="0 1 2 3 4 5 6 7 8"
    HYPS="H1 H2 H3"
fi
declare -A COND=([H1]=implied [H2]=explicit [H3]=vague)
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
minutes_left() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
BUNDLE=$METHODS/caa__${ACT_NAME}__nonone__L${L}_$SITE
FIT=$FITS/nonone/L${L}_$SITE
DRAWS=$ROOT/evaluation/draws/$ACT_NAME/Qwen3-8B/L${L}_$SITE
null_names() { for i in $NULL_ROWS; do printf '%s ' "covariance[$i]"; done; }
gen_arms() { printf '%s ' "$PUSH@$SITE=$X"; for n in $(null_names); do printf '%s ' "$n@$SITE=$X"; done; }
gencheck_files() {   # the gencheck files a hypothesis writes, without .jsonl
    echo none
    for a in "$PUSH" $(null_names); do echo "$a@$SITE+"; echo "$a@$SITE-"; done
}

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M'), $(minutes_left) min left; SMOKE=${SMOKE:-}"

# 0 setup ------------------------------------------------------------------------------------------------------------
echo "$TREND_SHA256  $SCRATCH/trend_L16.npz" | sha256sum -c --quiet || { stamp "trend_L16.npz is not the frozen one"; exit 1; }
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

# banks: the confirmatory ones must be the committed ones ------------------------------------------------------------
if [ -n "${SMOKE:-}" ]; then
    PAIRS=$OUT/smoke_pairs.txt
    $PY -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['pairs'][:3]))" "$NH_BANK/manifest.json" \
        > "$PAIRS"
else
    PAIRS=confirmatory
fi
BANKS=$OUT/banks
(cd "$ROOT/evaluation" && PYTHONPATH=$ROOT/evaluation:$PYTHONPATH $PY "$SCRATCH/implied.py" banks --pairs "$PAIRS" \
    --t0-bank "$BANK" --nh-bank "$NH_BANK" --out "$BANKS") || { stamp "banks FAILED"; exit 1; }
if [ -z "${SMOKE:-}" ]; then
    for t in implied vague; do
        cmp -s "$BANKS/$t/prompts.jsonl" "$COMMITTED_BANKS/$t/prompts.jsonl" \
            || { stamp "$t bank differs from the committed $COMMITTED_BANKS/$t"; exit 1; }
    done
fi

score() {   # every hypothesis with a gencheck directory so far
    local runs=() h
    for h in H1 H2 H3; do
        [ -d "$OUT/et/${COND[$h]}/gencheck" ] && runs+=("$h=$OUT/et/${COND[$h]}")
    done
    [ ${#runs[@]} -gt 0 ] || return 0
    # shellcheck disable=SC2046   # one argument per null
    (cd "$ROOT/evaluation" && PYTHONPATH=$ROOT/evaluation:$PYTHONPATH $PY "$SCRATCH/phrase_steer.py" score "${runs[@]}" \
        --push "$PUSH" --nulls $(null_names) --out "$OUT/analysis.json") > "$OUT/analysis.md" 2>&1 \
        || stamp "score FAILED (see $OUT/analysis.md)"
}

# H1, H2, H3 in the cut order --------------------------------------------------------------------------------------
for h in $HYPS; do
    cond=${COND[$h]}
    dir=$OUT/et/$cond
    mkdir -p "$dir"
    if [ "$cond" = explicit ]; then
        for f in items.jsonl skipped.jsonl calibration.json label_crosscheck.json; do
            ln -sfn "$BASE_SRC/$f" "$dir/$f"
        done
        bank=$BANK
        run=$ON_RUN
        extra="--extraction-index $ACT/index.jsonl --patch-source unit"
    else
        [ -e "$dir/calibration.json" ] || cp "$BASE_SRC/calibration.json" "$dir/calibration.json"
        stamp "$h $cond: thinking-on baseline ($(wc -l < "$BANKS/$cond/prompts.jsonl") prompts) and items; $(minutes_left) min left"
        (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u transfer_eval.py baseline items \
            --banks "$BANKS" --types "$cond" --t0-bank "$BANK" --t0-run "$ON_RUN" --t0-out "$BASE_SRC" \
            --activations "$ACT" --methods "$OUT/m/L$L" --draws "$DRAWS" --site "$SITE" --out "$OUT/et") \
            || { stamp "$h baseline FAILED or timed out: not run"; continue; }
        bank=$BANKS/$cond
        run=$dir/run
        extra="--fit-bank $BANK --patch-source ladder"
    fi
    (cd "$ROOT/evaluation" && PYTHONPATH=$ROOT/evaluation:$PYTHONPATH $PY "$SCRATCH/phrase_steer.py" pairs \
        "$dir/items.jsonl" --t0-bank "$BANK" --nh-bank "$NH_BANK" --pairs "$PAIRS") > "$dir/pair_ids.txt" \
        || { stamp "$h pairs FAILED: not run"; continue; }
    n_pairs=$(wc -w < "$dir/pair_ids.txt")
    [ "$n_pairs" -gt 0 ] || { stamp "$h: no complete pair: not run"; continue; }
    n_items=$(( 2 * n_pairs ))
    n_batches=$(( (n_items + MAX_BATCH - 1) / MAX_BATCH ))
    gen_batch=$(( (n_items + n_batches - 1) / n_batches ))
    arms=$(gen_arms)
    [ -n "${SMOKE:-}" ] && [ "$h" = H2 ] && arms=none            # replay_eval: "none" adds no arm, the noop only
    todo=0
    while read -r f; do
        [ -e "$dir/gencheck/$f.jsonl" ] || todo=$(( todo + 1 ))
    done < <(gencheck_files)
    [ "$arms" = none ] && todo=1
    need=$(awk -v r="$todo" -v b="$n_batches" -v m="$MIN_PER_BATCH" 'BEGIN { print int(r * b * m + 5) }')
    if [ "$(minutes_left)" -lt "$need" ]; then
        stamp "$h $cond: needs ~$need min, $(minutes_left) left: not run, nor anything after it (the spec's cut order)"
        break
    fi
    stamp "$h $cond: $n_pairs pairs, $n_batches batches of $gen_batch, $todo sign-runs (~$need min); $(minutes_left) min left"
    # shellcheck disable=SC2086   # extra and arms: flags and arm names, word-split on purpose
    (cd "$ROOT/evaluation" && timeout $(( $(minutes_left) * 60 )) $PY -u replay_eval.py items calibrate gencheck \
        --bank "$bank" --run "$run" --activations "$ACT" --methods "$OUT/m/L$L" --draws "$DRAWS" --out "$dir" \
        --site "$SITE" --write-span from_horizon $extra --replay-dtype float32 --tf32 --k 12 --replay-batch 8 \
        --gen-greedy --gen-pairs "$n_pairs" --gen-batch "$gen_batch" --gen-pair-offset 0 \
        --gen-pair-ids "$dir/pair_ids.txt" --gen-arms $arms) || stamp "$h FAILED or timed out"
    score
    stamp "$h done; $(minutes_left) min left"
done
score
cat "$OUT/analysis.md"
stamp "EXIT=0; $(minutes_left) min left"
