#!/usr/bin/env bash
# Qwen3-8B thinking-on baseline on the held-out T0 seed-1 bank (prompt_bank/data/t0_s1), with the settings of the
# t0_s0 run (results/qwen8b_quick_20261125/baseline): seeded sampling from the model's generation config, seed 0,
# 4,096-token cap, batch 48 on an 80 GB card (t0_s0 used 16; baseline.py steps it down on out-of-memory). baseline.py resumes from responses.jsonl.
# Run under box_genpatch_job.sh, which enforces the GPU deadline and stops the box:
#   bash -l box_genpatch_job.sh <instance id> <gpu deadline unix> <hard stop unix> 20 box_t0s1_baseline.sh \
#       /workspace/results/t0s1/log.txt
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=/venv/main/bin/python
OUT=/workspace/results/t0s1/Qwen3-8B__t0_s1__think
mkdir -p "$(dirname "$OUT")"
cd "$ROOT/prompt_bank"
echo "== $(date '+%H:%M:%S') baseline: Qwen3-8B thinking on, t0_s1 (700 prompts) -> $OUT"
$PY -u baseline.py --bank data/t0_s1 --model Qwen/Qwen3-8B --out "$OUT" --max-new-tokens 4096 --batch-size 48
echo "== $(date '+%H:%M:%S') baseline done"
