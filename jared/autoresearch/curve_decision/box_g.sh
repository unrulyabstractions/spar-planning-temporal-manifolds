#!/usr/bin/env bash
# Driver for box_job.sh: wait for phase F's output, then run phase G (the GPU is free by then).
set -euo pipefail
cd "$(dirname "$0")"
until [ -f /workspace/results/cd/F.jsonl ]; do sleep 20; done
sleep 30
echo "== $(date '+%H:%M:%S') F finished; phase G"
PHASES=G bash box_cd.sh
