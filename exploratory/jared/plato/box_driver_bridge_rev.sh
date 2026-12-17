#!/usr/bin/env bash
# The reverse bridge (BridgeSpec.md §8, pre-registered 2026-12-06): the main run's Gemma 4 centroids (centroids_m1.npz,
# L20), mapped by a Plato chat-anchor key fit on Gemma's layer-20 anchors from the forward run, in Alan's centroid edit
# on Qwen3-8B, phi-4 and Mistral-7B-Instruct-v0.3 (in that order), each at round(n_layers / 3). No Gemma GPU work.
# Run by autoresearch/box_genpatch_job.sh, which wraps the job in `timeout` up to the GPU deadline (unix seconds, passed
# on here) and stops the box itself afterwards:
#   bash -l -c 'bash exploratory/jared/autoresearch/box_genpatch_job.sh <instance> <gpu deadline> <hard stop> 10 \
#               ../plato/box_driver_bridge_rev.sh /workspace/results/bridge_rev/log.txt'
# The two source files are pushed beforehand into $SOURCE_DIR and checked against the forward run's sha256 here.
# Per recipient: wait for its download (the next one downloads meanwhile), preflight its tokenizer (" years" last, the
# chat template renders the bank's prompts, pbank knows its end-of-turn token), the recipient step, the score, drop.
# A recipient that fails its preflight, or cannot start with enough time left, is not run and gets a bridge_result.json
# saying why. Finished steps leave markers in $OUT/done; DRY_RUN=1 prints the commands (tests/test_bridge.py).
set -uo pipefail
DEADLINE=${1:?gpu deadline}
cd "$(dirname "$0")/.."                       # jared/
P=${BRIDGE_PYTHON:-/venv/main/bin/python}
OUT=${BRIDGE_OUT:-/workspace/results/bridge_rev}
MODELS=${BRIDGE_MODELS:-/workspace/models}
SOURCE_DIR=${BRIDGE_SOURCE_DIR:-/workspace/SPAR/bridge_rev_source}
case "$(basename "$OUT")" in
    bridge_rev*) ;;
    *) echo "refusing to write into $OUT: not a reverse-bridge results directory (earlier runs' results stay as they are)"; exit 2;;
esac
export HF_HOME=${HF_HOME:-/workspace/hf_plato} HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
mkdir -p "$OUT/fetched" "$OUT/done" "$OUT/logs" "$MODELS"
RECIPIENTS=(Qwen/Qwen3-8B microsoft/phi-4 mistralai/Mistral-7B-Instruct-v0.3)
# Minutes a recipient needs at the least (§7's 9 nulls per family) at the forward run's A100 rates, plus 15 for the
# score and slack; one that cannot start with this much left before the deadline is not run (§8).
need_minutes() {
    case "$1" in
        microsoft/phi-4) echo 75;;
        *) echo 50;;
    esac
}
TAG=g4; EXP=pk; NULLS=19
CENTROIDS=$SOURCE_DIR/centroids_m1.npz        # key L20; the forward run's copy of the main run's file
ANCHORS=$SOURCE_DIR/anchors_L20.npz           # Gemma 4's layer-20 chat anchors, saved by the forward run
CENTROIDS_SHA=a74d25070356df3a35c8c5df239ae11e11b6d939e15941a09f5574981c0089eb
ANCHORS_SHA=9b0aa986429bc8af925fe3645c6d282e75fbd8f74910b579077d3a204bbb93a4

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
# finished MODEL: its result is written (scored, or reported as not run); then it needs no download.
finished() { [ -e "$OUT/done/score_$(name_of "$1")" ] || [ -e "$OUT/done/not_run_$(name_of "$1")" ]; }
# not_run MODEL REASON: §8's "not run", recorded where its result would be.
not_run() {
    local n; n=$(name_of "$1")
    mkdir -p "$OUT/$n"
    printf '{"recipient": "%s", "tag": "%s", "not_run": "%s"}\n' "$1" "$TAG" "$2" > "$OUT/$n/bridge_result.json"
    touch "$OUT/done/not_run_$n"
    stamp "NOT RUN $1: $2"
}

# prefetch MODEL: download into $MODELS/<name>; leave a marker <name>.ok or <name>.failed in $OUT/fetched.
prefetch() {
    local n; n=$(name_of "$1")
    finished "$1" && { touch "$OUT/fetched/$n.ok"; return 0; }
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

stamp "reverse bridge into $OUT; models in $MODELS ($(disk)); GPU deadline $(date -d @"$DEADLINE" '+%H:%M')"
if [ -z "${DRY_RUN:-}" ]; then
    echo "$CENTROIDS_SHA  $CENTROIDS
$ANCHORS_SHA  $ANCHORS" | sha256sum -c --quiet || { stamp "the source files in $SOURCE_DIR are missing or not the forward run's: stopping"; exit 1; }
fi
prefetch "${RECIPIENTS[0]}"
for i in "${!RECIPIENTS[@]}"; do
    m=${RECIPIENTS[$i]}; n=$(name_of "$m")
    [ "$i" -lt "$(( ${#RECIPIENTS[@]} - 1 ))" ] && { prefetch "${RECIPIENTS[$((i + 1))]}" & }
    if finished "$m"; then stamp "skip (done before): $m"; continue; fi
    fetched "$m" || { not_run "$m" "no weights (download failed)"; continue; }
    if ! time_left $(( $(need_minutes "$m") * 60 )); then
        not_run "$m" "not enough time left before the GPU deadline"; drop "$m"; continue
    fi
    if ! done_or_run "preflight_$n" "$OUT/logs/preflight_$n.log" timeout 900 $P -m plato.bridge preflight \
            --tokenizer "$MODELS/$n" --out "$OUT/$n"; then
        not_run "$m" "preflight failed (see $n/preflight_$n.json: years token, chat template, pbank end-of-turn)"
        drop "$m"; continue
    fi
    # no arm starts in the last 15 minutes before the deadline; the step is killed 5 minutes before it
    done_or_run "recipient_$n" "$OUT/logs/recipient_$n.log" timeout $(( DEADLINE - 300 - $(date +%s) )) $P -m plato.bridge \
        recipient --model "$MODELS/$n" --out "$OUT/$n" --tag $TAG --exp $EXP --source-centroids "$CENTROIDS" \
        --source-centroid-key L20 --source-anchors "$ANCHORS" --nulls $NULLS --deadline $(( DEADLINE - 900 )) \
        || stamp "recipient $m did not finish every arm (exit 3: stopped at the deadline); scoring what is there"
    drop "$m"
    if [ -n "${DRY_RUN:-}" ] || [ -e "$OUT/$n/bridge_$TAG.json" ]; then
        done_or_run "score_$n" "$OUT/logs/score_$n.log" timeout 900 $P -m plato.bridge score --run "$OUT/$n" \
            --tag $TAG --exp $EXP --inclusion-rule --preflight "$OUT/$n/preflight_$n.json" \
            --result "$OUT/$n/bridge_result.json"
    else
        not_run "$m" "the recipient step failed before its key (see logs/recipient_$n.log)"
    fi
done
wait
stamp "driver done"
