#!/usr/bin/env bash
# Plato's Key box run (PlatoKeySpec.md §7b), in priority order. Run by autoresearch/box_genpatch_job.sh, which passes
# the GPU deadline (unix seconds) and stops the box afterwards:
#   bash -l -c 'bash exploratory/jared/autoresearch/box_genpatch_job.sh <instance> <gpu deadline> <hard stop> 10 \
#               ../plato/box_driver.sh /workspace/results/plato/log.txt'
# Run 1 (2026-12-03) filled the 150 GB disk by prefetching every extra model while Gemma 4 was still cached, so the
# extras now download one at a time, just before use, and each is deleted after (drop logs what it freed).
set -uo pipefail
DEADLINE=${1:?gpu deadline}
cd "$(dirname "$0")/.."                       # jared/
P=/venv/main/bin/python
OUT=/workspace/results/plato
mkdir -p "$OUT"
HUB=$($P -c 'import huggingface_hub.constants as c; print(c.HF_HUB_CACHE)')
EXTRAS="Qwen/Qwen3-4B Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B Qwen/Qwen3-14B"

stamp() { echo "== $(date '+%H:%M:%S') $*"; }
step() { stamp "start: $*"; "$@"; stamp "exit $?: $*"; }
prefetch() {
    $P -c "from huggingface_hub import snapshot_download; snapshot_download('$1', allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja', '*.txt'])" \
        > "$OUT/download_${1##*/}.log" 2>&1 && stamp "downloaded $1" || stamp "download FAILED $1"
}
drop() {
    local dir="$HUB/models--${1//\//--}"
    stamp "dropping $dir ($(du -sh "$dir" 2>/dev/null | cut -f1))"
    rm -rf "$dir"
    stamp "disk now: $(df -h /workspace | tail -1)"
}
time_left() { [ "$(date +%s)" -lt "$(( DEADLINE - $1 ))" ]; }

stamp "hub cache $HUB; disk $(df -h /workspace | tail -1)"
prefetch google/gemma-4-31B-it &
GEMMA_FETCH=$!
step $P -m plato.extract --model Qwen/Qwen3-8B --out "$OUT"
drop Qwen/Qwen3-8B
wait $GEMMA_FETCH
step $P -m plato.extract --model google/gemma-4-31B-it --out "$OUT"
# Leave 15 min after steering for the Phase A extras.
step $P -m plato.steer --out "$OUT" --deadline $(( DEADLINE - 900 ))
drop google/gemma-4-31B-it
for m in $EXTRAS; do
    time_left 300 || { stamp "out of time before $m"; break; }
    prefetch "$m"
    step $P -m plato.extract --model "$m" --out "$OUT" --sets facts,text,S,N,I
    drop "$m"
done
stamp "driver done"
