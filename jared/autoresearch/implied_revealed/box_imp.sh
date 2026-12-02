#!/usr/bin/env bash
# Driver for box_job.sh (SPEC.md §6): download, then run.py phases A V G S in one process. Arg 1 is the GPU deadline
# (unix time); run.py stops starting thinking-on batches 12 min before it, and box_job.sh's `timeout` enforces it.
# Usage (in tmux, bash -l): bash box_job.sh <instance id> <gpu deadline> <hard stop> 25 box_imp.sh /workspace/results/imp/log.txt
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")"
PY=/venv/main/bin/python
OUT=/workspace/results/imp
mkdir -p "$OUT"
stamp() { echo "== $(date '+%H:%M:%S') $*"; }
stamp "download Qwen/Qwen3-8B"
t0=$(date +%s)
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B')" > /dev/null 2>&1 \
    || { stamp "download FAILED"; exit 1; }
stamp "download took $(( $(date +%s) - t0 )) s"
$PY -u run.py --phase "${PHASES:-AVGS}" --out "$OUT" --deadline "$DEADLINE"
stamp "driver done, exit $?"
