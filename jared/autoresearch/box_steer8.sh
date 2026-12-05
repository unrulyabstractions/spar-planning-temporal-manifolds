#!/usr/bin/env bash
# E24 (Steer8NoHorizonSpec.md): push `trend` at every prompt token of 8-option no-horizon prompts. Part A (thinking
# off, forward passes), part B (thinking on, greedy reasoning), then the fp32 re-read of both. Each stage resumes per arm.
# Usage (in tmux, bash -l, under box_genpatch_job.sh): box_steer8.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/scratch"
PY=/venv/main/bin/python
OUT=/workspace/results/steer8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { echo "== $(date '+%H:%M:%S') $*"; }

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M')"
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B')" || { stamp "download FAILED"; exit 1; }
$PY -u steer8_nohorizon.py items --out $OUT > /dev/null || { stamp "items FAILED"; exit 1; }
stamp "part A"
$PY -u steer8_nohorizon.py partA --out $OUT --batch 16 || { stamp "part A FAILED"; exit 1; }
stamp "part B"
$PY -u steer8_nohorizon.py partB --out $OUT --deadline "$DEADLINE" || stamp "part B FAILED"
stamp "fp32 re-read"
$PY -u steer8_nohorizon.py fp32 --out $OUT --deadline "$DEADLINE" --batch 4 || stamp "fp32 FAILED"
$PY steer8_nohorizon.py report --out $OUT > /dev/null
stamp "done"
