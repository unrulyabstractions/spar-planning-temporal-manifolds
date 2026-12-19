#!/usr/bin/env bash
# Plato's Key run 4 (PlatoKeySpec.md §10, pre-registered 2026-12-05): B1 only, Qwen3-8B into five more recipients,
# text and chat keys. Run by autoresearch/box_genpatch_job.sh, which wraps the whole job in `timeout` up to the GPU
# deadline (unix seconds, passed on here) and stops the box itself afterwards:
#   bash -l -c 'bash exploratory/jared/autoresearch/box_genpatch_job.sh <instance> <gpu deadline> <hard stop> 10 \
#               ../plato/box_driver4.sh /workspace/results/plato5/log.txt'
# Every model is downloaded and extracted afresh (about 1-2 min of GPU each in run 3), not uploaded from plato4: the
# recipients' plato4 folders lack SD.npz, and the six folders hold 15 GB. Weights come from ModelScope, sha256-checked
# against Hugging Face's hashes (plato/fetch.py; Hugging Face's CDN stalled on two hosts on 2026-12-04), with Hugging
# Face itself as the fallback. The next model downloads while the current one runs; each is deleted after use.
# Resumable: a step that finished leaves a marker in $OUT/done and is skipped on a rerun.
# DRY_RUN=1 prints the GPU commands instead of running them and skips downloads (tests/test_plato.py runs it so).
set -uo pipefail
DEADLINE=${1:?gpu deadline}
cd "$(dirname "$0")/.."                       # jared/
P=${PLATO_PYTHON:-/venv/main/bin/python}
OUT=${PLATO_OUT:-/workspace/results/plato5}
MODELS=${PLATO_MODELS:-/workspace/models}
case "$OUT" in *plato4*) echo "refusing to write into run 3's results ($OUT)"; exit 2;; esac
export HF_HOME=${HF_HOME:-/workspace/hf_plato} HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
mkdir -p "$OUT/fetched" "$OUT/done" "$OUT/logs" "$MODELS"
ALL=facts,text,chat,S,N,I,SD
SOURCE=Qwen/Qwen3-8B
# §10 order: the four other developers, then the within-family upper bound.
RECIPIENTS=(google/gemma-2-9b-it microsoft/phi-4 mistralai/Mistral-7B-Instruct-v0.3 ibm-granite/granite-3.3-8b-instruct
            Qwen/Qwen3-14B)
KEYS=(text chat)

stamp() { echo "== $(date '+%H:%M:%S') $*"; }
name_of() { echo "${1##*/}"; }
disk() { df -h "$MODELS" | tail -1 | awk '{print $4 " free of " $2}'; }
time_left() { [ "$(date +%s)" -lt "$(( DEADLINE - $1 ))" ]; }
# run LOG CMD...: one GPU step, its output in its own log; true if it exited 0. DRY_RUN prints it instead.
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
# needs_gpu MODEL: false once every step for MODEL has its marker (then it need not be downloaded again).
needs_gpu() {
    local n; n=$(name_of "$1")
    [ -e "$OUT/done/extract_$n" ] || return 0
    [ "$1" = "$SOURCE" ] && return 1
    for key in "${KEYS[@]}"; do [ -e "$OUT/done/steer_${n}_$key" ] || return 0; done
    return 1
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
extract() {
    local n; n=$(name_of "$1")
    done_or_run "extract_$n" "$OUT/logs/extract_$n.log" timeout 2400 $P -m plato.extract --model "$MODELS/$n" \
        --out "$OUT" --sets "$ALL"
}
# steer RECIPIENT KEY: B1 only, at most 30 min, and never past the deadline's 10-min reserve.
steer() {
    local n stop; n=$(name_of "$1")
    stop=$(( $(date +%s) + 1800 )); [ "$stop" -gt "$(( DEADLINE - 600 ))" ] && stop=$(( DEADLINE - 600 ))
    time_left 900 || { stamp "out of time before steering $n $2"; return 1; }
    done_or_run "steer_${n}_$2" "$OUT/logs/steer_${n}_$2.log" timeout 2400 $P -m plato.steer --out "$OUT" \
        --source "$(name_of "$SOURCE")" --recipient "$MODELS/$n" --key "$2" --b1-only --deadline "$stop"
}

stamp "run 4 into $OUT; models in $MODELS ($(disk)); GPU deadline $(date -d @"$DEADLINE" '+%H:%M')"
# 1. The source: all its sets (the keys need its anchors, B1 its SD states); the first recipient downloads meanwhile.
prefetch "$SOURCE"
prefetch "${RECIPIENTS[0]}" &
if needs_gpu "$SOURCE"; then
    fetched "$SOURCE" && extract "$SOURCE"
fi
drop "$SOURCE"
[ -e "$OUT/done/extract_$(name_of "$SOURCE")" ] || { stamp "no source states: stopping"; exit 1; }
# 2. Each recipient: extract everything (SD is new), then B1 with both keys; the next one downloads meanwhile.
for i in "${!RECIPIENTS[@]}"; do
    m=${RECIPIENTS[$i]}
    fetched "$m" || { stamp "skipping $m: no weights"; continue; }
    [ "$i" -lt "$(( ${#RECIPIENTS[@]} - 1 ))" ] && { prefetch "${RECIPIENTS[$((i + 1))]}" & }
    if needs_gpu "$m"; then
        time_left 1200 || { stamp "out of time before $m"; drop "$m"; break; }
        if extract "$m"; then
            for key in "${KEYS[@]}"; do steer "$m" "$key"; done
        fi
    fi
    drop "$m"
done
wait
# 3. A1, A2 and B on what came back (A3 is not part of run 4's question and runs on the laptop if wanted).
run "$OUT/analysis_log.txt" timeout 1800 $P -m plato.analyze "$OUT" --skip-a3
stamp "driver done"
