#!/usr/bin/env bash
# Copy Alan's thinking-off result files from the branch origin/completion-plan-evidence into data/alan/ (git-ignored).
# Read-only on his branch: nothing there is changed. Rerun after `git fetch` to refresh.
set -euo pipefail
cd "$(dirname "$0")"
BR=${BR:-origin/completion-plan-evidence}
SRC=steering/evidence/results
for run in gpu_nothink gpu_prose gpu_qwen32b_L40; do
  mkdir -p "data/alan/$run"
  for f in $(git ls-tree --name-only "$BR" -- "../$SRC/$run/" | xargs -n1 basename); do
    case "$f" in generation.jsonl) continue;; esac   # large, not needed by the report card
    git show "$BR:$SRC/$run/$f" > "data/alan/$run/$f"
  done
done
git rev-parse "$BR" > data/alan/SOURCE_COMMIT
echo "copied from $BR ($(cat data/alan/SOURCE_COMMIT)) into data/alan/"
