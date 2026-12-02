#!/usr/bin/env bash
# Driver for box_job.sh: SPEC.md §4 phases (default ABCD) in one process. Arg 1 (the GPU deadline) is unused: the
# job wrapper's `timeout` enforces it. PHASES and OUT may be set in the environment.
set -euo pipefail
cd "$(dirname "$0")"
PHASES=${PHASES:-ABCD}
OUT=${OUT:-/workspace/results/cd}
echo "== $(date '+%H:%M:%S') run.py phases $PHASES -> $OUT"
/venv/main/bin/python -u run.py --phase "$PHASES" --out "$OUT"
echo "== $(date '+%H:%M:%S') driver done"
