#!/usr/bin/env bash
# The bridge (BridgeSpec.md, pre-registered 2026-12-06): Qwen3-8B's horizon centroids at layer 12, mapped by a Plato
# chat-anchor key, in the main run's centroid edit on Gemma 4 31B at layer 20 (plato/bridge.py). Run by
# autoresearch/box_genpatch_job.sh, which wraps the whole job in `timeout` up to the GPU deadline (unix seconds, passed
# on here) and stops the box itself afterwards (§7: GPU deadline 4.2 h after start, hard stop 4.6 h):
#   bash -l -c 'bash exploratory/jared/autoresearch/box_genpatch_job.sh <instance> <gpu deadline> <hard stop> 10 \
#               ../plato/box_driver_bridge.sh /workspace/results/bridge/log.txt'
# Models download as in run 5 (ModelScope first, sha256-checked; Hugging Face as the fallback); Gemma downloads while
# Qwen runs; each is deleted after use. Finished steps leave markers in $OUT/done; DRY_RUN=1 prints the commands
# instead (tests/test_bridge.py runs it so).
set -uo pipefail
DEADLINE=${1:?gpu deadline}
cd "$(dirname "$0")/.."                       # jared/
P=${BRIDGE_PYTHON:-/venv/main/bin/python}
OUT=${BRIDGE_OUT:-/workspace/results/bridge}
MODELS=${BRIDGE_MODELS:-/workspace/models}
case "$(basename "$OUT")" in
    bridge*) ;;
    *) echo "refusing to write into $OUT: not a bridge results directory (earlier runs' results stay as they are)"; exit 2;;
esac
export HF_HOME=${HF_HOME:-/workspace/hf_plato} HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
mkdir -p "$OUT/fetched" "$OUT/done" "$OUT/logs" "$MODELS"
SOURCE=Qwen/Qwen3-8B
RECIPIENT=google/gemma-4-31B-it
TAG=q8; EXP=pk; SOURCE_LAYER=12; RECIPIENT_LAYER=20; NULLS=19
M1_REPO=CodeReclaimers/spar-steering-gemma-4-31b
M1_FILE=steering/results/main_20261204/centroids_m1.npz

stamp() { echo "== $(date '+%H:%M:%S') $*"; }
name_of() { echo "${1##*/}"; }
disk() { df -h "$MODELS" | tail -1 | awk '{print $4 " free of " $2}'; }
time_left() { [ "$(date +%s)" -lt "$(( DEADLINE - $1 ))" ]; }
# run LOG CMD...: one step, its output in its own log; true if it exited 0. DRY_RUN prints it instead.
run() {
    local log=$1; shift
    if [ -n "${DRY_RUN:-}" ]; then echo "DRY: $* > $log"; return 0; fi
    stamp "start: $*"; "$@" > "$log" 2>&1; local rc=$?; stamp "exit $rc: $* (log $log)"; return $rc
}
# done_or_run MARKER LOG CMD...: skip if MARKER exists, else run and leave MARKER on success.
done_or_run() {
    local marker=$OUT/done/$1; shift
    if [ -e "$marker" ]; then stamp "skip (done before): $(basename "$marker")"; return 0; fi
    run "$@" && touch "$marker"
}
# needs_gpu MODEL: false once its step has its marker (then it need not be downloaded again).
needs_gpu() {
    if [ "$1" = "$SOURCE" ]; then [ ! -e "$OUT/done/source" ]; else [ ! -e "$OUT/done/recipient" ]; fi
}

# prefetch MODEL: download into $MODELS/<name>; leave a marker <name>.ok or <name>.failed in $OUT/fetched.
prefetch() {
    local n; n=$(name_of "$1")
    needs_gpu "$1" || { touch "$OUT/fetched/$n.ok"; return 0; }
    if [ -e "$OUT/fetched/$n.ok" ] && [ -d "$MODELS/$n" ]; then return 0; fi
    rm -f "$OUT/fetched/$n.ok" "$OUT/fetched/$n.failed"
    if [ -n "${DRY_RUN:-}" ]; then mkdir -p "$MODELS/$n"; touch "$OUT/fetched/$n.ok"; return 0; fi
    local log=$OUT/logs/download_$n.log
    if timeout 3000 $P -m plato.fetch "$1" "$MODELS/$n" > "$log" 2>&1; then
        touch "$OUT/fetched/$n.ok"; stamp "downloaded $1 from ModelScope ($(disk))"; return 0
    fi
    stamp "ModelScope download FAILED for $1, trying Hugging Face"
    rm -rf "${MODELS:?}/$n"
    if timeout 3000 $P -c "from huggingface_hub import snapshot_download; snapshot_download('$1', local_dir='$MODELS/$n', allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja', '*.txt', '*.tiktoken'])" \
        >> "$log" 2>&1; then
        touch "$OUT/fetched/$n.ok"; stamp "downloaded $1 from Hugging Face ($(disk))"
    else
        touch "$OUT/fetched/$n.failed"; stamp "download FAILED $1 (log $log)"
    fi
}
# fetched MODEL: wait for its marker (the download may run in the background); true if it downloaded.
fetched() {
    local n; n=$(name_of "$1")
    until [ -e "$OUT/fetched/$n.ok" ] || [ -e "$OUT/fetched/$n.failed" ]; do sleep 10; done
    [ -e "$OUT/fetched/$n.ok" ]
}
drop() { rm -rf "${MODELS:?}/$(name_of "$1")"; stamp "dropped $1; $(disk)"; }

stamp "bridge run into $OUT; models in $MODELS ($(disk)); GPU deadline $(date -d @"$DEADLINE" '+%H:%M')"
# 0. In the background: the main run's centroids for the §6 check (not needed for the result) and Gemma's weights.
done_or_run m1 "$OUT/logs/m1.log" timeout 900 $P -c "from huggingface_hub import hf_hub_download; hf_hub_download('$M1_REPO', '$M1_FILE', repo_type='dataset', local_dir='$OUT/m1')" &
prefetch "$SOURCE"
prefetch "$RECIPIENT" &
fetched "$SOURCE" || { stamp "no Qwen weights: stopping"; wait; exit 1; }
# 1. §6 preflight, tokenizers only: Qwen's from its download, Gemma's from the hub (small files, before its weights).
done_or_run preflight "$OUT/logs/preflight.log" timeout 900 $P -m plato.bridge preflight \
    --tokenizer "$MODELS/$(name_of "$SOURCE")" "$RECIPIENT" --out "$OUT" \
    || { stamp "preflight FAILED (see $OUT/preflight_*.json): stopping"; drop "$SOURCE"; wait; exit 1; }
# 2. The source: Alan's centroid stage on Qwen3-8B at layer 12 (its own replace share), and its chat anchors.
if needs_gpu "$SOURCE"; then
    done_or_run source "$OUT/logs/source.log" timeout 3600 $P -m plato.bridge source --model "$MODELS/$(name_of "$SOURCE")" \
        --out "$OUT/qwen" --tag $TAG --layer $SOURCE_LAYER \
        || { stamp "source FAILED: stopping"; drop "$SOURCE"; wait; exit 1; }
fi
drop "$SOURCE"
# 3. The recipient: Gemma's anchors, the key, its own centroid stage (reference arms), replace_q8 and moveto_q8, then
#    the nulls. No arm starts in the last 15 minutes before the GPU deadline (an arm and the score must fit).
fetched "$RECIPIENT" || { stamp "no Gemma weights: stopping"; wait; exit 1; }
if needs_gpu "$RECIPIENT"; then
    if time_left 1800; then
        done_or_run recipient "$OUT/logs/recipient.log" timeout $(( DEADLINE - 300 - $(date +%s) )) $P -m plato.bridge \
            recipient --model "$MODELS/$(name_of "$RECIPIENT")" --out "$OUT/gemma" --tag $TAG --layer $RECIPIENT_LAYER \
            --exp $EXP --source-centroids "$OUT/qwen/centroids_$TAG.npz" --source-centroid-key L$SOURCE_LAYER \
            --source-anchors "$OUT/qwen/anchors_L$SOURCE_LAYER.npz" --nulls $NULLS --deadline $(( DEADLINE - 900 )) \
            || stamp "recipient did not finish every arm (exit 3: stopped at the deadline); scoring what is there"
    else
        stamp "out of time before the recipient"
    fi
fi
drop "$RECIPIENT"
wait
# 4. The report card, the pass rule (§5) and the validity checks (§6), on CPU.
run "$OUT/logs/score.log" timeout 900 $P -m plato.bridge score --run "$OUT/gemma" --tag $TAG --exp $EXP \
    --layer $RECIPIENT_LAYER --m1 "$OUT/m1/$M1_FILE" --source-run "$OUT/qwen" --source-exp $TAG \
    --source-layer $SOURCE_LAYER --preflight "$OUT/preflight_$(name_of "$SOURCE").json" \
    "$OUT/preflight_$(name_of "$RECIPIENT").json" --result "$OUT/bridge_result.json"
stamp "driver done"
