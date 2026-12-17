#!/usr/bin/env bash
# Plato's Key run 3 (PlatoKeySpec.md §9, 2026-12-04): new model families, the chat-anchor key, a second steering
# target. Run by autoresearch/box_genpatch_job.sh, which passes the GPU deadline (unix seconds) and stops the box:
#   bash -l -c 'bash exploratory/jared/autoresearch/box_genpatch_job.sh <instance> <gpu deadline> <hard stop> 20 \
#               ../plato/box_driver2.sh /workspace/results/plato2/log.txt'
# Downloads (2026-12-04, two Czech hosts): Hugging Face's CDN fell to 0.03-1 MB/s (xet: nothing) while other servers
# gave 100 MB/s. Weights now come from the same repos on ModelScope, sha256-checked against Hugging Face's own hashes
# (plato/fetch.py), into /workspace/models/<name>; the next model downloads in the background while the current one
# computes, and each folder is deleted after use (the log shows the disk).
set -uo pipefail
DEADLINE=${1:?gpu deadline}
cd "$(dirname "$0")/.."                       # jared/
P=/venv/main/bin/python
OUT=/workspace/results/plato2
MODELS=/workspace/models
export HF_HOME=/workspace/hf_plato HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
mkdir -p "$OUT" "$HF_HOME" "$MODELS" "$OUT/fetched"
ALL=facts,text,chat,S,N,I,SD
PHASE_A=facts,text,chat,S,N,I
LLAMA=unsloth/Llama-3.1-8B-Instruct           # Meta's repo: "awaiting a review" for the box token (2026-12-04)

stamp() { echo "== $(date '+%H:%M:%S') $*"; }
step() { stamp "start: $*"; "$@"; local rc=$?; stamp "exit $rc: $*"; return $rc; }
disk() { df -h /workspace | tail -1 | awk '{print $4 " free of " $2}'; }
time_left() { [ "$(date +%s)" -lt "$(( DEADLINE - $1 ))" ]; }

# prefetch MODEL: download; leave a marker <name>.ok or <name>.failed in $OUT/fetched.
prefetch() {
    local name=${1##*/}
    if timeout 3000 $P -m plato.fetch "$1" "$MODELS/$name" > "$OUT/download_$name.log" 2>&1; then
        touch "$OUT/fetched/$name.ok"; stamp "downloaded $1 ($(disk))"
    else
        touch "$OUT/fetched/$name.failed"; stamp "download FAILED $1"
    fi
}
# fetched MODEL: wait for its marker (the download runs in the background); true if it downloaded.
fetched() {
    local name=${1##*/}
    until [ -e "$OUT/fetched/$name.ok" ] || [ -e "$OUT/fetched/$name.failed" ]; do sleep 10; done
    [ -e "$OUT/fetched/$name.ok" ]
}
# wait_disk GB: block until at least GB are free (background downloads must not fill the disk under a running model).
wait_disk() { until [ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge "$1" ]; do sleep 30; done; }
drop() { rm -rf "${MODELS:?}/${1##*/}"; stamp "dropped $1; $(disk)"; }
# extract MODEL SETS SECONDS_NEEDED: wait for the download, then extract.
extract() {
    time_left "$3" || { stamp "out of time before $1"; return 1; }
    fetched "$1" || return 1
    step timeout 2400 $P -m plato.extract --model "$MODELS/${1##*/}" --out "$OUT" --sets "$2"
}
# steer RECIPIENT KEY MINUTES: at most MINUTES, and never past the reserve kept for what follows.
steer() {
    local stop=$(( $(date +%s) + $3 * 60 )); [ "$stop" -gt "$(( DEADLINE - 2700 ))" ] && stop=$(( DEADLINE - 2700 ))
    time_left 3600 || { stamp "out of time before steering $1 $2"; return 1; }
    step timeout $(( $3 * 60 + 600 )) $P -m plato.steer --out "$OUT" --recipient "$MODELS/${1##*/}" --key "$2" \
        --deadline "$stop"
}

stamp "models from ModelScope into $MODELS; disk $(disk)"
# 1. The reference (and steering source), then the new families, Phase A only; each next download overlaps.
FIRST=(Qwen/Qwen3-8B "$LLAMA" allenai/Olmo-3-7B-Instruct microsoft/phi-4 mistralai/Mistral-7B-Instruct-v0.3
       ibm-granite/granite-3.3-8b-instruct google/gemma-4-31B-it)
prefetch "${FIRST[0]}" &
for i in 0 1 2 3 4 5; do
    m=${FIRST[$i]}
    fetched "$m"; prefetch "${FIRST[$((i + 1))]}" &
    if [ "$m" = Qwen/Qwen3-8B ]; then sets=$ALL; else sets=$PHASE_A; fi
    extract "$m" "$sets" 600; drop "$m"
done
# 2. Gemma 4 with the chat key (run 2 already has the text key on Gemma); Olmo-3.1-32B downloads meanwhile.
OLMO32=allenai/Olmo-3.1-32B-Instruct
fetched google/gemma-4-31B-it; ( wait_disk 75; prefetch "$OLMO32" ) &
extract google/gemma-4-31B-it "$ALL" 3600 && steer google/gemma-4-31B-it chat 50; drop google/gemma-4-31B-it
# 3. A second, non-Gemma, non-Qwen steering target, both keys; run 2's models and the second tier download meanwhile.
LATER=(google/gemma-2-9b-it HuggingFaceTB/SmolLM3-3B swiss-ai/Apertus-8B-Instruct-2509 tiiuae/Falcon3-10B-Instruct
       Qwen/Qwen3-4B Qwen/Qwen3-14B Qwen/Qwen3-1.7B Qwen/Qwen3.5-2B)
fetched "$OLMO32"
( for m in "${LATER[@]}"; do wait_disk 45; prefetch "$m"; done ) &
extract "$OLMO32" "$ALL" 3600 && { steer "$OLMO32" chat 45; steer "$OLMO32" text 45; }; drop "$OLMO32"
# 4. Gemma-2 and the second tier, then run 2's Qwen models again (chat anchors for A3 within Qwen).
for m in "${LATER[@]}"; do
    extract "$m" "$PHASE_A" 2100 || { time_left 2100 || break; }; drop "$m"
done
# 5. The analysis needs the GPU for A3's key fits and random keys (minutes here, hours on a CPU).
step timeout 1800 $P -m plato.analyze "$OUT" --device cuda --a3-nulls 100 > "$OUT/analysis_log.txt" 2>&1
stamp "driver done"
