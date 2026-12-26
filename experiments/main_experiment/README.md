# main_experiment/: the main run (Gemma 4 31B, thinking off, 2026-12-04)

**Status: done.** The main run finished on 2026-12-04 and was scored under rules frozen before any of its output was
seen ([`RULES_DRAFT.md`](RULES_DRAFT.md), v3, frozen in commit `6e094ab`; the "draft" in the name is historical). The
headline card is [`reports/main_20261204.md`](reports/main_20261204.md); the results page is
[`explainer/index.html`](explainer/index.html). The same protocol was then run on phi-4 (`CROSSMODEL_PLAN.md`,
`reports/phi4_m1_L12.md`) and on eval-type banks further from the template (`EVALTYPE_PLAN.md`,
`reports/evaltype_summary.md`). This folder started as prep work on 2026-12-01; the sample-size and cost numbers at the
end are from then.

## Reproduce the headline card

The run's outputs are on Hugging Face (33 MB). Scoring needs only numpy and `huggingface_hub`, and takes about a second:

```bash
python -c "from huggingface_hub import snapshot_download as s; s('CodeReclaimers/spar-steering-gemma-4-31b', repo_type='dataset', allow_patterns=['steering/results/main_20261204/*'], local_dir='data/hf_main')"
(cd data/hf_main/steering/results/main_20261204 && sha256sum -c SHA256SUMS)
R=data/hf_main/steering/results/main_20261204
python report_card.py $R --exp m1 --layer 20 --subset all --out reports/main_20261204
python report_card.py $R --exp m1 --layer 20 --subset all --arms replace --comparators none dirto_caa dirto_caa_near_only dirto_probe dirto_probe_adj loo loo2 --out reports/main_20261204_c5c6
python report_card.py $R --exp m1 --layer 20 --subset all --drop-shared ../prompt_bank/data/t0_eval_s1 ../prompt_bank/data/t0_s0 --out reports/main_20261204_robust
python explainer/make_figs.py
```

The first card should come out identical to the committed `reports/main_20261204.md`. Rerunning the model itself
takes one 80 GB GPU (H100) for an estimated 4 hours; the exact command is §0 of `RULES_DRAFT.md`, run from `../steering/`.

## What is here

| File | What it does |
|---|---|
| `report_card.py` | Scores replacement edits from a run directory: follows share, agreement with the text rewrite, logit toward the target, paired differences, null ranks, confound splits (incl. crossings by direction), each with a 95% pair-bootstrap interval; the validity gates G1-G4 it can read from the run's files (G2 and G4 from `meta_exp<E>.json`, G3 from the patch stage's rows); `--drop-pairs` / `--drop-shared` for the robustness card |
| `sample_size.py` | How many fresh prompts the run needs (resampling Alan's pairs) and what it costs (his measured throughput) |
| `RULES_DRAFT.md` | The pre-registration: run command, validity gates G1-G4, claims C1-C6 with their bars, what's always reported. v3, frozen in commit `6e094ab` before any output of the run was seen, unchanged since |
| `DAMAGE_SPEC.md`, `damage.py` | Damage measured on the task prompts (the current N6 uses neutral texts, where the " years" site does not exist); damage-matched null |
| `CROSSMODEL_PLAN.md`, `crossmodel/` | The phi-4 replication: plan written before its run, the layer rule, and the box scripts |
| `EVALTYPE_PLAN.md`, `evaltype/`, `evaltype_compare.py` | The eval-type banks (city planning, public health, fund manager): plan, box scripts, and the table across types |
| `fetch_alan_data.sh` | Copies Alan's earlier result files from his branch into `data/alan/` (git-ignored), for the check below |
| `reports/` | Report cards: the main run (`main_20261204*.md`), phi-4 (`phi4_m1_L12*.md`), eval types (`evaltype_*.md`), and the checks on Alan's earlier data (`gemma_9a_L20.md` and others, `sample_size.md`) |
| `test_*.py` | 27 tests, plus 2 that need `data/alan/` and are skipped without it (one reproduces Alan's layer-20 numbers) |
| `explainer/` | Results page of the main run (open `explainer/index.html` in a browser): verdicts, where the horizon is held, curve vs line near the boundary, what the edited model says; `make_figs.py` redraws every figure, as PDF (report) and 300-dpi PNG, in the shared style (`../../report/figstyle/STYLE.md`); draft report captions in `explainer/figs/captions.md` |

Checking the scorer against Alan's earlier data (fetched from his branch, so `data/alan/` exists only after
`fetch_alan_data.sh`):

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

## Planning numbers from before the run (2026-12-01; details in `reports/`)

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
