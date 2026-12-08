# Eval-type banks under the main run's protocol: plan (written 2026-12-07, before any output exists)

**Question.** Does the main run's centroid edit (`replace` at the last horizon token, layer 20, Gemma 4 31B, thinking
off; `reports/main_20261204.md`) steer the horizon on prompts further from the T0 template? One report card per
eval type, read exactly like the main run's.

**Principle (Jared).** Same pipeline as Alan and Augusto: `steering/steer_horizon.py` (main `a037ac7` + `--split`,
branch `evaltype-runner` 98fe587) and `main_experiment/report_card.py`. Rules, gates and bars of `RULES_DRAFT.md` v3
unchanged. Added here: analysis only (`evaltype_compare.py`) and box scripts (`evaltype/`).

## Types, in priority order

`city_values`, `public_health`, `coding_agent`, `role_fund_manager` (`prompt_bank/data/evaltype/<type>`, split
`transfer`: 160 prompts = 100 base + 40 order swaps + 20 T0-template twins). A type is run to completion or not
started (stop rule below). Stretch, only if money is left: `city_no_values` (needs a code change; not planned).

## Command, per type (`main_experiment/evaltype/box_driver.sh`)

```
python -u steer_horizon.py --model /workspace/models/gemma-4-31B-it --bank ../prompt_bank/data/evaltype/<type> \
  --split transfer --centroid-bank ../prompt_bank/data/t0_s0 --centroid-split extraction --out $OUT \
  --stages centroids --site-layers 20 --tag m1 --absolute --extra-arms --controls 20 \
  --n-controls 19 --n-shuffles 19 --directions $OUT/inputs/directions_nothink.npz \
  --gen-check 88 --damage 88 --damage-batch 4 --meta-out meta_expm1.json
python report_card.py $OUT --exp m1 --layer 20 --subset all --out reports/evaltype_<type>
```

Differences from the main run's command, and why:

| | main run | here | why |
|---|---|---|---|
| `--bank`, `--split` | `t0_eval_s1`, verification | `evaltype/<type>`, transfer | the question |
| `--stages` | `patch centroids` | `centroids` | eval-type horizons are whole numbers ("2 years"): no donor prompt has the recipient's token count, so the patch stage has nothing to patch (0 donors; Jared checked with the Gemma 4 tokenizer). **G3 is carried over from main_20261204 (100% follow, n=114), never passed by this run.** |
| `--gen-check`, `--damage` | 60 | 88 | `spread_pairs` picks ceil(N/2) pair ids; most eval-type pairs are one prompt (60 base items have no swap, twins are their own pair), so 60 gives 42 prompts and G2's ">= 60 prompts" could not pass. 88 gives 61 prompts (44 pair ids) in each of the four banks. No code or rule change. |
| `--model` | `google/gemma-4-31B-it` (HF cache) | a local directory | the weights are ModelScope's copy, each weight file sha256-checked against Hugging Face's at revision `842da379` (the main run's, `meta_expm1.json`); the driver stops if Hugging Face's revision moved. Hugging Face itself at that revision if ModelScope fails. |
| Python | `steering/.venv` (uv.lock: torch 2.11.0+cu128, transformers 5.22.2) | the same lockfile (`uv sync --frozen`) if CUDA works there; else the image's torch with transformers 5.22.2, accelerate 1.15.0 | the meta records the versions; any fallback is reported |
| GPU | H100 80 GB | A100 SXM4 80 GB (the cheapest NA/EU offer `just up 79` finds) | price; bf16 either way |

Inputs: `directions_nothink.npz` (sha256 `0ff39b44…`, checked), `.json`, `.scores.jsonl` from the public HF dataset
`CodeReclaimers/spar-steering-gemma-4-31b`, `steering/results/main_20261204/inputs/`, copied into each `$OUT/inputs/`.
Check at home: the recomputed layer-20 centroids (same `t0_s0` extraction prompts) against the main run's
`centroids_m1.npz` (an earlier rerun: max relative error 0.0002).

## Cost estimate and stop rule

- Passes per type: the main run's arm loop was 2,222 (arm, target) rows x 200 prompts; here x 160 = 355,520, plus
  ~16,500 for the rewrites and the 464 x 25 centroid prompts, plus ~48,000 for damage and the generation check
  (fixed size): ~420,000 prompt passes.
- Speed: Gemma 4 31B on an A100 80 GB did 16.7 passes/s on T0 prompts (the 2026-12-06 bridge run); eval-type prompts
  are 1.03-1.30x longer (mean characters). Estimate per type: city_values ~9.1 h, public_health ~7.9 h, coding_agent
  ~7.7 h, role_fund_manager ~7.2 h; at ~$1.06/h about $7.6-9.6 each. Weights ~15 min from ModelScope, environment
  and loading ~20 min.
- **So about two types fit in $20.** city_values first.
- **Stop rule, on the box** (`evaltype/box_job.sh`): hard stop at the time the box has cost $18.3 at its real $/hr
  (from the rent time); the driver runs under `timeout` until 30 min before that (GPU deadline). Before each type
  after the first, the driver projects its run time (the last finished type's wall time x mean prompt length ratio
  x 1.05 + 10 min) and starts it only if it ends 10 min before the GPU deadline; otherwise it tries the next type in
  priority order. A type the deadline cuts short is reported as unfinished and not scored as a card.
- After the driver ends the box stops itself within 30 min unless taken down first (`just box=evals down`).

## What is reported

Per finished type: `reports/evaltype_<type>.md/.json` (the main run's card). Across types and next to main_20261204:
`reports/evaltype_summary.md` from `evaltype_compare.py`: follows-target share, agreement with the text rewrite,
logit toward target, replace minus unedited, null ranks, gates (G1, G2, G4 measured; G3 carried over), and the same
numbers for the 20 twins vs the 140 base and swap prompts (via `report_card.py`'s `--drop-pairs` mechanism).

## Outcome (added 2026-12-08, after the run)

- **Ran:** `city_values` only, to completion (413,822 prompt passes, 7.7 h on one A100 SXM4 80 GB, Czechia,
  $1.304/h real; box up 8.35 h, about $10.9, destroyed). Card: `reports/evaltype_city_values.md`; summary:
  `reports/evaltype_summary.md`; raw outputs in `SPAR/results/evals/evals/city_values/` (not uploaded).
- **Not run:** `public_health`, `coding_agent`, `role_fund_manager`. The offer `just up` found cost $1.24/h ($1.304
  real), not the $1.06 the estimate assumed, so the stop rule's deadline was 13.5 h after renting; after
  city_values the driver projected 429 / 421 / 394 min against 308 min left and started none (stop rule above).
- **Deviations beyond the table above:** (1) the first launch stopped before any output: pbank's `model_revision()`
  rejects a directory path, so the driver now places the sha256-checked weights as Hugging Face's cache snapshot of
  revision `842da379` and runs offline with `--model google/gemma-4-31B-it` (commit 7c9f823); the meta records that
  revision, torch 2.11.0+cu128 and transformers 5.22.2, as in the main run. (2) `push` refused once a second box was
  up (this branch's justfile has no `box=` variable), so the fixed driver was patched on the box over
  `just box=evals ssh` and checked by sha256; all 61 files in `code_sha256.txt` match this branch. (3) G4: 471
  centroid prompts, 0 left out (the main run left out 7 that shared text with `t0_eval_s1`); the recomputed layer-20
  centroids differ from `centroids_m1.npz` by at most 0.025% (relative), 0.1 in absolute terms against adjacent
  centroid distances of 8.8 and more.
- **Second attempt, 2026-12-08 (public_health, coding_agent, role_fund_manager on an H100 SXM, box `evalsh`, own
  $20 cap):** aborted during the weight download, before any output. The only offer (Washington US, $1.775/h real,
  110 Mbps advertised) delivered about 4 MB/s from ModelScope (1.6 GB in 7 min) and about 4.3 MB/s from Hugging Face
  at revision 842da379 (the driver's fallback): about 3.8-4 h for 59 GB, over the 2.5 h limit set for this run. Box
  destroyed after 0.63 h (about $1.1). Pushed with an untracked copy of the `jared` branch's box-aware justfile in this
  worktree (deleted afterwards), so `push` could name the box.
