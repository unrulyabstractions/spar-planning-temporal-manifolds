#!/usr/bin/env bash
# The bridge on eval-type banks (BridgeEvalsSpec.md, pre-registered 2026-12-07): the forward run's key and mapped
# Qwen3-8B centroids, reused as they are (not refit), in Alan's centroid edit on Gemma 4 31B at layer 20, with the
# items of four eval-type banks in turn (city_values, public_health, coding_agent, role_fund_manager). No Qwen work.
# Run by autoresearch/box_genpatch_job.sh, which wraps the job in `timeout` up to the GPU deadline (unix seconds, passed
# on here) and stops the box itself afterwards:
#   bash -l -c 'bash exploratory/jared/autoresearch/box_genpatch_job.sh <instance> <gpu deadline> <hard stop> 20 \
#               ../plato/box_driver_bridge_evals.sh /workspace/results/bridge_evals/log.txt'
# The forward run's files are pushed beforehand into $SOURCE_DIR (qwen/, gemma/) and checked against their sha256 here.
# Per type: preflight (the unit is the last horizon token of every rewrite), the recipient step, the score. Type i may
# run until DEADLINE - (types after it) x NEED_MIN, so every later type keeps the time it needs at 9 nulls per family;
# that is also the deadline of §7's rate check. A type that cannot start with NEED_MIN left before its deadline is not
# run and gets a bridge_result.json saying why. Finished steps leave markers in $OUT/done; DRY_RUN=1 prints the
# commands instead (tests/test_bridge.py).
set -uo pipefail
DEADLINE=${1:?gpu deadline}
cd "$(dirname "$0")/.."                       # jared/
P=${BRIDGE_PYTHON:-/venv/main/bin/python}
OUT=${BRIDGE_OUT:-/workspace/results/bridge_evals}
MODELS=${BRIDGE_MODELS:-/workspace/models}
SOURCE_DIR=${BRIDGE_SOURCE_DIR:-$(cd ../.. && pwd)/bridge_evals_source}
case "$(basename "$OUT")" in
    bridge_evals*) ;;
    *) echo "refusing to write into $OUT: not an eval-type bridge results directory (earlier runs' results stay as they are)"; exit 2;;
esac
export HF_HOME=${HF_HOME:-/workspace/hf_plato} HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
mkdir -p "$OUT/fetched" "$OUT/done" "$OUT/logs" "$MODELS"
RECIPIENT=google/gemma-4-31B-it
TYPES=(city_values public_health coding_agent role_fund_manager)
BANKS=$(cd ../.. && pwd)/experiments/prompt_bank/data/evaltype
TAG=q8; EXP=pk; LAYER=20; SOURCE_LAYER=12; NULLS=19
# Minutes a type needs at the least (§7's 9 nulls per family): the forward run's A100 rates scaled to 160 items
# (~125 min), plus the score and slack.
NEED_MIN=135
M1_REPO=CodeReclaimers/spar-steering-gemma-4-31b
M1_FILE=steering/results/main_20261204/centroids_m1.npz
# The forward run's files (~/SPAR/results/bridge/bridge/), as it wrote them.
SHAS="92de3bbebfbfe41bf16793d4c9df400d255b422a1d0fcf5e8b3348810febf8fc  qwen/centroids_q8.npz
1e337c2712666bed6bc4f048ad5854b98bf8275d5c6e25d2ae14d9289fd474a7  qwen/anchors_L12.npz
eaa905095cdda4faaed657aea7d9273dba70a0faea706db7707c9f9d663cd26a  gemma/key_q8.json
705c21a796ed6c64c643311e7a7d20a3dd8f6ee388c7bd173b13b0fa0b988a51  gemma/key_q8.npz
ac5bdc1f226bee13a8206ee55e1ae46b6387d1703d22658f8d35c0b4c6ec2787  gemma/mapped_q8.npz
9b0aa986429bc8af925fe3645c6d282e75fbd8f74910b579077d3a204bbb93a4  gemma/anchors_L20.npz"

stamp() { echo "== $(date '+%H:%M:%S') $*"; }
name_of() { echo "${1##*/}"; }
disk() { df -h "$MODELS" | tail -1 | awk '{print $4 " free of " $2}'; }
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
finished() { [ -e "$OUT/done/score_$1" ] || [ -e "$OUT/done/not_run_$1" ]; }
# not_run TYPE REASON: recorded where its result would be.
not_run() {
    mkdir -p "$OUT/$1"
    printf '{"type": "%s", "tag": "%s", "not_run": "%s"}\n' "$1" "$TAG" "$2" > "$OUT/$1/bridge_result.json"
    touch "$OUT/done/not_run_$1"
    stamp "NOT RUN $1: $2"
}
# fetch MODEL: download into $MODELS/<name> (ModelScope first, sha256-checked; Hugging Face as the fallback).
fetch() {
    local n; n=$(name_of "$1")
    if [ -e "$OUT/fetched/$n.ok" ] && [ -d "$MODELS/$n" ]; then return 0; fi
    if [ -n "${DRY_RUN:-}" ]; then mkdir -p "$MODELS/$n"; touch "$OUT/fetched/$n.ok"; return 0; fi
    local log=$OUT/logs/download_$n.log
    if timeout 3000 $P -m plato.fetch "$1" "$MODELS/$n" > "$log" 2>&1; then
        touch "$OUT/fetched/$n.ok"; stamp "downloaded $1 from ModelScope ($(disk))"; return 0
    fi
    stamp "ModelScope download FAILED for $1, trying Hugging Face"
    rm -rf "${MODELS:?}/$n"
    if timeout 3000 $P -c "from huggingface_hub import snapshot_download; snapshot_download('$1', local_dir='$MODELS/$n', allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja', '*.txt', '*.tiktoken'])" \
        >> "$log" 2>&1; then
        touch "$OUT/fetched/$n.ok"; stamp "downloaded $1 from Hugging Face ($(disk))"; return 0
    fi
    stamp "download FAILED $1 (log $log)"; return 1
}

stamp "eval-type bridge into $OUT; models in $MODELS ($(disk)); GPU deadline $(date -d @"$DEADLINE" '+%H:%M')"
if [ -z "${DRY_RUN:-}" ]; then
    (cd "$SOURCE_DIR" && echo "$SHAS" | sha256sum -c --quiet) \
        || { stamp "the forward run's files in $SOURCE_DIR are missing or changed: stopping"; exit 1; }
fi
# The main run's centroids, for §6's centroid check (in the background; not needed for the result).
done_or_run m1 "$OUT/logs/m1.log" timeout 900 $P -c "from huggingface_hub import hf_hub_download; hf_hub_download('$M1_REPO', '$M1_FILE', repo_type='dataset', local_dir='$OUT/m1')" &
GEMMA=$MODELS/$(name_of "$RECIPIENT")
all_done=1
for T in "${TYPES[@]}"; do finished "$T" || all_done=0; done
[ "$all_done" = 1 ] || fetch "$RECIPIENT" || { stamp "no Gemma weights: stopping"; wait; exit 1; }
for i in "${!TYPES[@]}"; do
    T=${TYPES[$i]}
    if finished "$T"; then stamp "skip (done before): $T"; continue; fi
    TYPE_DEADLINE=$(( DEADLINE - (${#TYPES[@]} - 1 - i) * NEED_MIN * 60 ))
    if [ "$(date +%s)" -gt "$(( TYPE_DEADLINE - NEED_MIN * 60 ))" ]; then
        not_run "$T" "not enough time left before the GPU deadline"; continue
    fi
    stamp "$T: may run until $(date -d @"$TYPE_DEADLINE" '+%H:%M')"
    if ! done_or_run "preflight_$T" "$OUT/logs/preflight_$T.log" timeout 900 $P -m plato.bridge preflight \
            --tokenizer "$GEMMA" --out "$OUT/$T" --bank "$BANKS/$T" --split transfer; then
        not_run "$T" "preflight failed (see $T/preflight_$(name_of "$RECIPIENT").json)"; continue
    fi
    # no arm starts in the last 15 minutes before the type's deadline; the step is killed 5 minutes before it
    done_or_run "recipient_$T" "$OUT/logs/recipient_$T.log" timeout $(( TYPE_DEADLINE - 300 - $(date +%s) )) $P -m \
        plato.bridge recipient --model "$GEMMA" --out "$OUT/$T" --tag $TAG --layer $LAYER --exp $EXP \
        --source-centroids "$SOURCE_DIR/qwen/centroids_$TAG.npz" --source-centroid-key L$SOURCE_LAYER \
        --source-anchors "$SOURCE_DIR/qwen/anchors_L$SOURCE_LAYER.npz" --nulls $NULLS \
        --deadline $(( TYPE_DEADLINE - 900 )) --bank "$BANKS/$T" --split transfer --reuse "$SOURCE_DIR/gemma" \
        || stamp "recipient $T did not finish every arm (exit 3: stopped at its deadline); scoring what is there"
    if [ -n "${DRY_RUN:-}" ] || [ -e "$OUT/$T/bridge_$TAG.json" ]; then
        wait        # the m1 download
        done_or_run "score_$T" "$OUT/logs/score_$T.log" timeout 900 $P -m plato.bridge score --run "$OUT/$T" \
            --tag $TAG --exp $EXP --layer $LAYER --m1 "$OUT/m1/$M1_FILE" \
            --preflight "$OUT/$T/preflight_$(name_of "$RECIPIENT").json" --result "$OUT/$T/bridge_result.json"
    else
        not_run "$T" "the recipient step failed before its key (see logs/recipient_$T.log)"
    fi
done
rm -rf "${GEMMA:?}"; stamp "dropped $RECIPIENT; $(disk)"
wait
stamp "driver done"
