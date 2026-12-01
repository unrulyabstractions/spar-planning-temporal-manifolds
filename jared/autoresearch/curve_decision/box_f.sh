#!/usr/bin/env bash
# Driver for box_job.sh: wait for phase E's last file, then run phase F (the GPU is free by then).
set -euo pipefail
cd "$(dirname "$0")"
until [ -f /workspace/results/cd/E_positions.jsonl ]; do sleep 20; done
sleep 30
echo "== $(date '+%H:%M:%S') E finished; phase F"
PHASES=F bash box_cd.sh
