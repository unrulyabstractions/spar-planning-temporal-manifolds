#!/usr/bin/env bash
# trace_reread (trace_reread/SPEC.md): teacher-forced replay only. Download Qwen3-8B, then score.py runs the plans
# (inputs/plan_<set>.json.gz, built locally by build_plan.py) set by set until the deadline.
# Usage (in tmux, bash -l, under box_genpatch_job.sh): box_trace_reread.sh <deadline unix time>
set -uo pipefail
DEADLINE=${1:?deadline (unix time)}
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
PY=/venv/main/bin/python
export PYTHONPATH=$ROOT/prompt_bank:$ROOT/steering:$ROOT/evaluation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { echo "== $(date '+%H:%M:%S') $*"; }

stamp "start; deadline $(date -d @"$DEADLINE" '+%H:%M')"
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B')" || { stamp "download FAILED"; exit 1; }
stamp "downloaded; scoring"
$PY -u jared/autoresearch/trace_reread/score.py "$DEADLINE" --out /workspace/results/trace_reread
stamp "EXIT=$?"
