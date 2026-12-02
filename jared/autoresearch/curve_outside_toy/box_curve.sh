#!/usr/bin/env bash
# Driver for box_job.sh: the forward-pass extraction of SPEC.md §3. Arg 1 (the GPU deadline) is unused: the job
# wrapper's `timeout` enforces it.
set -euo pipefail
cd "$(dirname "$0")"
echo "== $(date '+%H:%M:%S') extract start"
/venv/main/bin/python -u extract.py --banks banks.jsonl --out /workspace/results/curve
echo "== $(date '+%H:%M:%S') extract done"
