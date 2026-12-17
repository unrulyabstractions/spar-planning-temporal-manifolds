#!/usr/bin/env bash
# The forward bridge run (BridgeResults.md, 2026-12-06), its nulls completed from 9 to 19 per family: a supplement;
# the pre-registered verdict stays the K = 9 one (§7 dropped K during the run, before any output was seen).
# Run by autoresearch/box_genpatch_job.sh, which wraps the job in `timeout` up to the GPU deadline and stops the box:
#   bash -l -c 'bash exploratory/jared/autoresearch/box_genpatch_job.sh <instance> <gpu deadline> <hard stop> 10 \
#               ../plato/box_driver_bridge19.sh /workspace/results/bridge/log19.txt'
# Beforehand, from ~/SPAR: `just box=bridge19 push bridge19_source` (the forward run's directory as bridge/, and the
# main run's centroids_m1.npz flat: push skips any path with a `results` component). Steps: copy that directory to
# the forward run's own path $OUT once (readout and record checked against the forward run's sha256; later the
# readout must still begin with the forward run's), Gemma 4's weights (ModelScope, Hugging Face as the fallback),
# plato.bridge_more_nulls --check, the missing draws (rows of draws 0..8 are skipped), then plato.bridge score into
# bridge_result_k19.json (bridge_result.json, the K = 9 verdict, is left as it is; the K = 9 card is kept as *_k9).
set -uo pipefail
DEADLINE=${1:?gpu deadline}
cd "$(dirname "$0")/.."                       # jared/
P=${BRIDGE_PYTHON:-/venv/main/bin/python}
OUT=${BRIDGE_OUT:-/workspace/results/bridge}
SOURCE=${BRIDGE19_SOURCE:-/workspace/SPAR/bridge19_source}
MODELS=${BRIDGE_MODELS:-/workspace/models}
export HF_HOME=${HF_HOME:-/workspace/hf_plato} HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
RECIPIENT=google/gemma-4-31B-it
GEMMA=$MODELS/gemma-4-31B-it
TAG=q8; EXP=pk; LAYER=20; NULLS=19
M1=$OUT/m1/steering/results/main_20261204/centroids_m1.npz
SOURCE_ARGS=(--run "$OUT/gemma" --tag $TAG --source-centroids "$OUT/qwen/centroids_q8.npz" --source-centroid-key L12
             --source-anchors "$OUT/qwen/anchors_L12.npz" --nulls $NULLS)

stamp() { echo "== $(date '+%H:%M:%S') $*"; }
# run LOG CMD...: one step, its output in its own log; true if it exited 0.
run() {
    local log=$1; shift
    stamp "start: $*"; "$@" > "$log" 2>&1; local rc=$?; stamp "exit $rc: $* (log $log)"; return $rc
}

stamp "bridge19 into $OUT; GPU deadline $(date -d @"$DEADLINE" '+%H:%M')"
# 1. The forward run's directory at its own path, once.
if [ ! -e "$OUT/gemma/readout.jsonl" ]; then
    echo "9e3704cb910b0e3666b395fcbb929a95285df14863836b71a69bef3acaf56531  $SOURCE/bridge/gemma/readout.jsonl
4eda97ab1f05fc4fd2a860a00b88400a5f977ce781409e7e2d89372cdbfc46cc  $SOURCE/bridge/gemma/bridge_q8.json
ac5bdc1f226bee13a8206ee55e1ae46b6387d1703d22658f8d35c0b4c6ec2787  $SOURCE/bridge/gemma/mapped_q8.npz
a74d25070356df3a35c8c5df239ae11e11b6d939e15941a09f5574981c0089eb  $SOURCE/centroids_m1.npz" | sha256sum -c --quiet \
        || { stamp "the pushed files in $SOURCE are missing or not the forward run's: stopping"; exit 1; }
    mkdir -p "$OUT" "$(dirname "$M1")"
    cp -a -n "$SOURCE/bridge/." "$OUT/"
    cp -a -n "$SOURCE/centroids_m1.npz" "$M1"
    stamp "copied the forward run's directory into $OUT"
fi
cmp -s -n "$(stat -c%s "$SOURCE/bridge/gemma/readout.jsonl")" "$SOURCE/bridge/gemma/readout.jsonl" "$OUT/gemma/readout.jsonl" \
    || { stamp "$OUT/gemma/readout.jsonl does not begin with the forward run's rows: stopping"; exit 1; }
mkdir -p "$OUT/logs" "$MODELS"
# 2. What is present and what will run (no model needed).
run "$OUT/logs/check19.log" $P -m plato.bridge_more_nulls --check "${SOURCE_ARGS[@]}" \
    || { stamp "check FAILED (see $OUT/logs/check19.log): stopping"; exit 1; }
# 3. Gemma 4's weights.
if [ ! -e "$OUT/fetched/gemma19.ok" ]; then
    if timeout 3000 $P -m plato.fetch $RECIPIENT "$GEMMA" > "$OUT/logs/download19.log" 2>&1; then
        stamp "downloaded $RECIPIENT from ModelScope"
    else
        stamp "ModelScope download FAILED, trying Hugging Face"
        rm -rf "$GEMMA"
        timeout 3000 $P -c "from huggingface_hub import snapshot_download; snapshot_download('$RECIPIENT', local_dir='$GEMMA', allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja', '*.txt', '*.tiktoken'])" \
            >> "$OUT/logs/download19.log" 2>&1 || { stamp "download FAILED (log $OUT/logs/download19.log): stopping"; exit 1; }
        stamp "downloaded $RECIPIENT from Hugging Face"
    fi
    touch "$OUT/fetched/gemma19.ok"
fi
# 4. The missing draws. No arm starts in the last 15 minutes before the GPU deadline (the score must fit).
run "$OUT/logs/more_nulls.log" timeout $(( DEADLINE - 300 - $(date +%s) )) $P -m plato.bridge_more_nulls \
    --model "$GEMMA" "${SOURCE_ARGS[@]}" --deadline $(( DEADLINE - 900 )) \
    || stamp "not every draw ran (exit 3: stopped at the deadline); scoring what is there"
# 5. The score at the K the run reached, into new files.
for ext in md json; do
    [ -e "$OUT/gemma/card_${EXP}_${TAG}_L${LAYER}_k9.$ext" ] \
        || cp -a "$OUT/gemma/card_${EXP}_${TAG}_L${LAYER}.$ext" "$OUT/gemma/card_${EXP}_${TAG}_L${LAYER}_k9.$ext"
done
run "$OUT/logs/score19.log" timeout 900 $P -m plato.bridge score --run "$OUT/gemma" --tag $TAG --exp $EXP \
    --layer $LAYER --m1 "$M1" --source-run "$OUT/qwen" --source-exp $TAG --source-layer 12 \
    --preflight "$OUT/preflight_Qwen3-8B.json" "$OUT/preflight_gemma-4-31B-it.json" --result "$OUT/bridge_result_k19.json"
stamp "driver done"
