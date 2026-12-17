# main_experiment/: prep work for the thinking-off main run (Evaluations, 2026-12-01)

**Status: prep, not decided.** Written ahead of the team's decision to adopt Alan's thinking-off proposal
(`origin/completion-plan-evidence`, `steering/evidence/`), to save time if it is adopted. Self-contained: nothing
outside this folder is changed, and nothing here is imported by other code. If someone else does it, or we don't need
it, drop the folder or the branch `main-exp-analysis`; nothing else depends on it.

## What is here

| File | What it does |
|---|---|
| `report_card.py` | Scores replacement edits from a run directory: follows share, agreement with the text rewrite, logit toward the target, paired differences, null ranks, confound splits (incl. crossings by direction), each with a 95% pair-bootstrap interval; the validity gates G1-G4 it can read from the run's files (G2 and G4 from `meta_exp<E>.json`, G3 from the patch stage's rows); `--drop-pairs` / `--drop-shared` for the robustness card |
| `sample_size.py` | How many fresh prompts the run needs (resampling Alan's pairs) and what it costs (his measured throughput) |
| `RULES_DRAFT.md` | Draft rules written before the run: gates, claims C1-C6 with bars, what's always reported. Blanks for Alan |
| `DAMAGE_SPEC.md`, `damage.py` | Damage measured on the task prompts (the current N6 uses neutral texts, where the " years" site does not exist); damage-matched null |
| `fetch_alan_data.sh` | Copies Alan's result files from his branch into `data/alan/` (git-ignored) |
| `reports/` | Outputs on Alan's data: `gemma_9a_L20.md` (+ L26, prose, Qwen3-32B), `sample_size.md` |
| `test_*.py` | 18 tests; one reproduces Alan's layer-20 numbers when `data/alan/` is present |
| `explainer/` | Results page of the main run (open `explainer/index.html` in a browser): verdicts, where the horizon is held, curve vs line near the boundary, what the edited model says; `make_figs.py` redraws every figure |

```bash
./fetch_alan_data.sh
python report_card.py data/alan/gpu_nothink --exp 9a --layer 20 --out reports/gemma_9a_L20
# Friday's run (fresh bank: score every prompt), and the robustness card without the pairs whose (H, D) occurs in t0_s0
python report_card.py results/<T> --exp <T> --layer 20 --subset all --out reports/main_<T>
python report_card.py results/<T> --exp <T> --layer 20 --subset all --drop-shared ../prompt_bank/data/t0_eval_s1 ../prompt_bank/data/t0_s0 --out reports/main_<T>_robust
python sample_size.py data/alan/gpu_nothink --out reports/sample_size.md
python -m pytest -q .
```

Needs only numpy (and torch for `damage.py`'s per-prompt part). Runs in under a second.

## Input contract (what the run must write, whichever code path it uses)

The same files Alan's `gpu_run.py` writes, so the report card works on his data today and on the main run unchanged:

- `items.jsonl`, one row per prompt, in a fixed order: `pair_id`, `near_first`, `regime`, `rstar` (implied return),
  `l` (log10 horizon / far delay), `d_far` (far delay, years), optionally `selection_half`.
- `readout.jsonl`, one row per (exp, arm, layer, where, x): `y` = list of logit(far) - logit(near), aligned with
  items. For target arms, x = log10(target horizon in years). Unedited rows: `exp "0"`, `arm "unsteered"` (or
  `unsteered:meta_exp<E>` for the process that ran experiment E). Text rewrites: `layer null`, `where ""`.
  Nulls are found by name: `randto<k>` (random, sized to moveto's step), `shufto<k>` (shuffled curves, moveto form),
  `randrep<k>` (random, sized to replace's step) and `shufrep<k>` (replace by a shuffled curve's centroid).
- Optional `damage.jsonl` (see `DAMAGE_SPEC.md`).

## Checked against Alan's numbers

On `gpu_nothink`, experiment 9a, layer 20, report half (62 high-return prompts), the report card gives replace 87.1%,
moveto 87.2%, own 86.3%, text 90.4%, no edit 53.5%, size-matched line 81.7%, fitted line 79.9%: identical to
`analysis2.txt`. Moveto - line +5.5 [+3.0, +8.2] (his [+2.9, +8.1], different bootstrap draws). Crossing/same-side
split identical (90.6% / 86.0%, n = 556 / 586). Qwen3-32B layer 40 also matches (69.7 / 66.2 / 48.9 / 72.0%).

## What the numbers say for planning (details in `reports/`)

- **Sample size.** ~100 high-return pairs (~300 prompts from a fresh bank; 65% of pairs are high-return) narrow the
  curve-vs-line interval to about +-1.4 points. If the true gap is Alan's 5.5, a 3-point bar is cleared 93% of the
  time, a 5-point bar 10%, the original 10-point bar never. The bar is the real decision (question A6).
- **Push check.** The low-return check has only 14 pairs today; `moveto`'s interval reaches 10.5 points. A ~3x larger
  bank brings it to about +-2.5.
- **Cost.** About 42 prompt passes/s on one H100. Headline arms + K = 19 random + 19 shuffled at 400 prompts: ~2.9 h,
  ~$5; with K = 99: ~13.5 h, ~$23. Plus ~0.5 h per launch for loading. Thinking-on generation is the expensive part.
- **New outcomes.** Agreement with the text rewrite at the same target (replace 94.6% [92.1, 96.8]) is a finer
  measure than "follows" (no edit already "follows" 53.5% by chance); the logit moved toward the target is the
  continuous version (+10.8 logits for replace, +11.8 for the text rewrite).
