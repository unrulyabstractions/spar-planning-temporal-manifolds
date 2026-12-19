#!/bin/bash
# Assemble a self-consistent snapshot of this repo's code, prompt datasets, run indices, figures and
# result tables into DEST (e.g. ~/spar-planning-temporal-manifolds/exploratory/alan). Copies code from the
# committed tree (git archive HEAD), never from the working tree, and refuses to run on a dirty tree.
# Full activations (runs/*/acts_????.safetensors, ~14 GB per run) are NOT copied unless --with-acts RUN is
# given; compact subsets written by scripts/export_subset.py (subset.json + acts_subset_*) ARE copied.
# Activation SUBSETS are not copied either (they go to the Hugging Face dataset, see snapshot/README-shared.md) unless
# --with-subsets is given. Files Alan excluded from the shared snapshot (reference PDFs, the Astra review, the 09-24
# update draft) are removed after the archive step. snapshot/README-shared.md becomes DEST/README.md.
# Usage: scripts/make_snapshot.sh DEST [--with-acts RUN_NAME ...] [--with-subsets]
set -eu
cd "$(dirname "$0")/.."
DEST=${1:?DEST}; shift || true
if [ -n "$(git status --porcelain)" ]; then echo "working tree is dirty; commit first" >&2; exit 1; fi
HASH=$(git rev-parse --short HEAD)
mkdir -p "$DEST"
echo "snapshot of CodeReclaimers/SPAR-2026 @ $HASH -> $DEST"
# 1. committed code and docs — but NOT this repo's .gitignore, which ignores data/, runs/ and figures/
#    (the snapshot must carry them); write a snapshot-appropriate one instead
git archive HEAD | tar -x -C "$DEST"
rm -f "$DEST"/*.pdf "$DEST"/astra-recommendations-*.md "$DEST"/update-20260924.md
cp snapshot/README-shared.md "$DEST/README.md"
WITH_SUBSETS=0; for a in "$@"; do [ "$a" = --with-subsets ] && WITH_SUBSETS=1; done
printf '.venv/\n__pycache__/\n*.pyc\n*.egg-info/\n.pytest_cache/\n.idea/\n' > "$DEST/.gitignore"
# 2. regenerable prompt datasets (small) and run indices / metadata (small), figures and tables
mkdir -p "$DEST/data/prompts" "$DEST/runs" "$DEST/figures"
cp -r data/prompts/. "$DEST/data/prompts/"
for d in data/prompts_*/; do [ -d "$d" ] && cp -r "$d" "$DEST/data/"; done   # prompt files used on rented instances
for d in runs/vast_logs_*/; do [ -d "$d" ] && cp -r "$d" "$DEST/runs/"; done  # instance logs (not runs: no meta.json)
for r in runs/*/; do
  [ -f "$r/meta.json" ] || continue          # only run folders (vast_logs_* and the like are copied above)
  n=$(basename "$r"); mkdir -p "$DEST/runs/$n"
  cp "$r/index.parquet" "$r/meta.json" "$DEST/runs/$n/"
  # shareable activation subsets (scripts/export_subset.py), if present
  [ -f "$r/subset.json" ] && cp "$r/subset.json" "$DEST/runs/$n/"
  [ -f "$r/subset.json" ] && [ $WITH_SUBSETS = 1 ] && cp "$r"/acts_subset_*.safetensors "$DEST/runs/$n/"
  for f in "$r"/SHA256SUMS.*; do [ -f "$f" ] && cp "$f" "$DEST/runs/$n/"; done
done
cp runs/*.log "$DEST/runs/" 2>/dev/null || true          # capture, analysis, chain, verify and test logs
cp -r figures/. "$DEST/figures/"
# share one plotly.min.js instead of one per figure directory
first=$(ls "$DEST"/figures/*/plotly.min.js 2>/dev/null | head -1)
if [ -n "$first" ]; then
  cp "$first" "$DEST/figures/plotly.min.js"
  for f in "$DEST"/figures/*/plotly.min.js; do rm "$f"; done
  for h in "$DEST"/figures/*/*.html; do sed -i 's|src="plotly.min.js"|src="../plotly.min.js"|' "$h"; done
fi
# 3. optional activations
while [ $# -gt 0 ]; do
  case "$1" in --with-acts) shift; cp runs/"$1"/acts_*.safetensors "$DEST/runs/$1/"; echo "copied activations for $1";; --with-subsets) ;; esac; shift
done
# 4. manifest
{
  echo "snapshot_commit: $HASH"; echo "snapshot_date: $(date -u +%FT%TZ)"; echo "source: https://github.com/CodeReclaimers/SPAR-2026"
  echo "runs:"; for r in runs/*/; do [ -f "$r/meta.json" ] || continue; n=$(basename "$r"); echo "  - $n: $(python3 -c "import json;m=json.load(open('$r/meta.json'));print(m['model_name'], m.get('n_prompts'), 'prompts;', m.get('started','?'), '->', m.get('finished','?'))")"; done
  echo "activation_subsets: $(ls "$DEST"/runs/*/acts_subset_*.safetensors 2>/dev/null | wc -l) files ($(du -ch "$DEST"/runs/*/acts_subset_*.safetensors 2>/dev/null | tail -1 | cut -f1))"
  for j in "$DEST"/runs/*/subset.json; do [ -f "$j" ] && echo "  - $(basename "$(dirname "$j")"): $(python3 -c "import json;m=json.load(open('$j'));print('layers', m['layers'], 'positions', m['positions'])")"; done
  echo "full_activations_included: $(ls "$DEST"/runs/*/acts_????.safetensors 2>/dev/null | wc -l) shard files"
} > "$DEST/SNAPSHOT.yaml"
du -sh "$DEST" | cut -f1 | xargs -I{} echo "snapshot size {}"
# 5. guard: if DEST is inside a git repo, none of data/ runs/ figures/ may be ignored there
if git -C "$DEST" rev-parse --show-toplevel > /dev/null 2>&1; then
  ign=$(git -C "$DEST" check-ignore "$DEST/data" "$DEST/runs" "$DEST/figures" 2>/dev/null || true)
  if [ -n "$ign" ]; then echo "ERROR: snapshot paths are git-ignored in the destination repo:" >&2; echo "$ign" >&2; exit 1; fi
  echo "guard: data/, runs/, figures/ are not ignored in the destination repo"
fi
