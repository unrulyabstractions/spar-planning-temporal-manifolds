#!/usr/bin/env bash
# E25 (Steer8PatchSpec.md): subspace patching and along-the-curve steering of a stated horizon across 8 options.
# Part A (thinking off, forward passes: map, curve fit, arms), then part B (thinking on, greedy reasoning). Each stage
# resumes per arm and starts no arm it can't finish before the deadline.
# Usage (in tmux, bash -l, under box_genpatch_job.sh): box_steer8_patch.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/scratch"
PY=/venv/main/bin/python
OUT=/workspace/results/steer8_patch
CACHE=/workspace/cache_steer8_patch     # L16 states and the fit (~0.4 GB), not synced
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1           # the Xet download hung at 10/15 files for 30 min on 2026-12-04
stamp() { echo "== $(date '+%H:%M:%S') $*"; }

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M')"
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B')" || { stamp "download FAILED"; exit 1; }
$PY -u steer8_patch.py items --out $OUT > /dev/null || { stamp "items FAILED"; exit 1; }
stamp "part A"
$PY -u steer8_patch.py partA --out $OUT --cache $CACHE --batch 32 --deadline "$DEADLINE" || { stamp "part A FAILED"; exit 1; }
$PY steer8_patch.py report --out $OUT > /dev/null
stamp "part B"
$PY -u steer8_patch.py partB --out $OUT --cache $CACHE --batch 16 --gen-batch 64 --deadline "$DEADLINE" || stamp "part B FAILED"
$PY steer8_patch.py report --out $OUT > /dev/null
stamp "done"
