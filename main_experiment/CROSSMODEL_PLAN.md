# phi-4 under the main run's protocol: plan (written 2026-12-10, before any phi-4 output of this run exists)

**Question.** Does the main run's result (`reports/main_20261204.md`: Gemma 4 31B, thinking off, `replace` at the last
horizon token) hold on a second model family? `microsoft/phi-4` (40 blocks, revision `2db69c1c`), bf16, one report card
in the main run's format. Qwen3-14B was planned too and is not run (Jared, 2026-12-10).

**Rules.** `RULES_DRAFT.md` v3 unchanged: gates G1-G4, claims C1-C4 and C6 with their bars, the intervals, K = 19 per
null family, what is always reported. Scored with `report_card.py` as the main run was. Pipeline: `steering/steer_horizon.py`
at this branch (main 61780b4 plus the donor change below). Added: `crossmodel/layer_rule.py` (analysis) and the box
scripts `crossmodel/{box_driver.sh,box_job.sh}` (copies of `evaltype/`'s, adapted).

## Layers, fixed by rule before the test bank is run

The main run's layers were chosen on Gemma's earlier patch run on `t0_s0`'s verification split, never on the test
bank. The same is done for phi-4: `steer_horizon.py --bank t0_s0 --stages patch --layer-step 2`, then
`layer_rule.py`:

- **Edit layer L:** the layer whose mirror donor patch at the last horizon token alone follows the donor most often
  on the selection half (high-return items whose donor prompt reads the other way; smallest layer on a tie). Alan's
  rule for Qwen3-32B (`PLAN2.md` round 6, layer 40). On Gemma's `t0_s0` run it gives **20**, the main run's layer
  (`test_layer_rule.py`).
- **G3 layer:** the lower middle of the layers whose all-token mirror patch follows the donor on >= 95% of that set
  (`PLAN.md` amendment 2; Gemma: layers 1-26, so **13**, the main run's G3 layer). If none reaches 95%: the layers
  within 95% of the best.
- **Stop rule (Jared, before the run):** if G1 (the report card's definition) fails on `t0_s0` in this selection
  run, the main stage is not run; the box is destroyed and that is reported.

`--layer-step 2` (Gemma's run used 4) only makes the last-token profile finer on a 40-block model.

## Main stage

The main run's command (`RULES_DRAFT.md` section 0) with `--model microsoft/phi-4 --site-layers L --controls L`, tag
`m1`, `--donor-fallback`, and no `--directions`:

```
python -u steer_horizon.py --model microsoft/phi-4 --donor-fallback --bank ../prompt_bank/data/t0_eval_s1 \
  --centroid-bank ../prompt_bank/data/t0_s0 --centroid-split extraction --out <RES>/main --stages patch centroids \
  --site-layers L --tag m1 --absolute --extra-arms --controls L --n-controls 19 --n-shuffles 19 --gen-check 60 \
  --damage 60 --damage-batch 4 --meta-out meta_expm1.json
python report_card.py <RES>/main --exp m1 --layer L --g3-layer G3 --subset all --out reports/phi4_m1_L<L>
python report_card.py ... --drop-shared ../prompt_bank/data/t0_eval_s1 ../prompt_bank/data/t0_s0 --out reports/phi4_m1_L<L>_robust
```

Differences from the main run, and why:

| | main run | here | why |
|---|---|---|---|
| model, layers | Gemma 4 31B, L20, G3 at L13 | phi-4, L and G3 by the rules above | the question |
| `--donor-fallback` | no | yes | phi-4 writes digits in chunks ("10.71" = "10" "." "71"): without it 74 of 200 test prompts get a mirror donor, with it 198. Donors try the recipient's own decimals first (`steer/donors.py`, this branch); no change for Gemma or Qwen, where one token per digit allows only one count. Affects the patch stage and G3 only |
| `--directions` (C5 `dirto_*` arms) | yes | **not run** | the chain (thinking-off baseline on `t0_s0`, `extract.py`, `extract_horizon.py --no-thinking`, `fit_site_directions.py`) is untested on phi-4 and `fit_site_directions.py` assumes 60 layers (`ALL_LAYERS`): a code change plus three GPU steps for a comparator, not the headline. C5 is not reported |
| code | runner `a037ac7` | main `61780b4` + this branch | since then: `--split` and the months/weeks unit fix, no change for `t0` banks (all horizons in years) |
| GPU | H100 80 GB | A100 80 GB (cheapest NA/EU offer) | price; bf16 either way |

Before the test bank: a hook gate (`tools/check_hook.py --no-thinking`, layer 20, 8 prompts) and a smoke run of the
main command's shape on 20 `t0_s0` verification prompts and 50 centroid prompts.

## Cost and stop rules

- Main stage about 520,000 prompt passes (the main run's 537,766 less its `dirto` arms). Gemma 31B did 16.7 passes/s
  on an A100; phi-4 (14.7B) is expected at about 30-40/s: 3.6-4.8 h. Weights (29 GB), environment, smoke and
  selection about 1 h. About 5-6 h, $5-8 at $1.0-1.3/h.
- **Cap $15 all-inclusive, enforced on the box** (`box_job.sh`): hard stop when the box has cost $14 at its real $/h
  from the rent time; the driver runs under `timeout` until 30 min before that. Before the main stage the driver
  projects its time from the selection run's passes/s (x 1.15 + 10 min) and does not start it unless it ends 10 min
  before that deadline.
- After the driver ends the box stops itself within 30 min unless taken down first; results are synced and the box
  destroyed from home.
