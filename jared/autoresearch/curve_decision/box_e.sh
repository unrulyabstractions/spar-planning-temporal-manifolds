#!/usr/bin/env bash
# Driver for box_job.sh: wait for phase D's last file, then run phase E (the GPU is free by then).
set -euo pipefail
cd "$(dirname "$0")"
until [ -f /workspace/results/cd/D_attn.npz ]; do sleep 20; done
sleep 30
echo "== $(date '+%H:%M:%S') D finished; phase E"
PHASES=E bash box_cd.sh
