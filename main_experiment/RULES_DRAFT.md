# Main experiment: rules written before the run (DRAFT v2, 2026-12-03)

Status: **draft for the team to check before Friday's run (2026-12-04)**. v1 (2026-12-01) had two blanks for Alan; both
are filled from his answers (2026-12-02). Items still open are marked **[OPEN-n]** and listed in §6. Once the team
agrees, this file is frozen (committed, with the commit hashes of `report_card.py` and `steering/steer_horizon.py`)
*before* any test prompt is run. Changes since v1 are listed at the end.

Everything below is scored by `report_card.py` (same "follows" definition as Alan's `analyze2.py`). Its numbers on
Alan's earlier data are in `reports/gemma_9a_L20.md` ("Today" below); the sample-size reasoning is in
`reports/sample_size.md`. Independent checks of the bank and the runner: workspace notes `bank-check-t0_eval_s1.md`,
`runner-review-pr29.md`.

## 0. Fixed before the run

| Item | Value |
|---|---|
| Model, mode | Gemma 4 31B it, thinking off, bf16 (fp32 does not fit one 80 GB GPU) |
| Readout | y = logit(far label) - logit(near label) after "I choose:", one forward pass |
| Test prompts | `prompt_bank/data/t0_eval_s1` (Jared, PR #30; seed 1, sha256 `c9ac3094871f…`), verification split only: 200 prompts = 100 items x 2 option orders. Never used to fit or choose anything |
| Analysis subset | all 200 test prompts (`report_card.py --subset all`; the default `report` would drop half). Claims on the 140 high-return prompts (r* >= 0.10, 70 pairs); the push check on the 44 low-return prompts (r* < 0.07, 22 items) |
| Fitting data | centroids and the fitted line: `t0_s0` extraction split, minus every prompt whose text equals a test prompt apart from the horizon (`--centroid-bank`; 464 of 471 used, 7 left out). Fitted directions (caa, caa_near_only, probe, probe_adj): `fit_site_directions.py` on all `t0_s0` extraction prompts (see G4) |
| Edit site | the last horizon token (" years", 200 of 200 test prompts) at layer 20 for the centroid arms, fixed in advance (not re-selected on the new bank); all horizon tokens at layer 13 for the donor patch |
| Targets | 25 absolute horizons, log10(years) = -0.2 to +2.2 in steps of 0.1 (Alan's 9a grid) |
| Counted pairs | (prompt, target) with \|t - log10(far delay)\| >= 0.2 decades |
| Intervals | 95%, bootstrap over prompt pairs (both orders together), B = 2000, seed 0 |
| Nulls | K = 19 size-matched random steps (`randto`) and K = 19 shuffled-horizon curves (`shufto`), seeds fixed in the code (p floor 0.05). **[OPEN-1]** K = 19 or 99. Both families are sized to `moveto`'s step: see C1 and **[OPEN-2]** |
| Headline arm | `replace` (the centroid written in place of the activation). `moveto` is run and reported; `replace` carries the claims (Alan, 2026-12-02) |
| Multiple claims | no correction across C1-C6: each claim has its own bar, fixed here. Said so in the report |
| Run command | `steering/steer_horizon.py` on main (PR #29, commit 20b6314), below. **[OPEN-3]** directions file, damage N, who launches, which machine |
| Scoring | `report_card.py results/<T> --exp <T> --layer 20 --subset all --out reports/main_<T>`; robustness card (§3): the same plus `--drop-shared ../prompt_bank/data/t0_eval_s1 ../prompt_bank/data/t0_s0`. The card also prints the gates G1-G4 it can read from the run's files |

```
python -u steer_horizon.py --model google/gemma-4-31B-it --bank ../prompt_bank/data/t0_eval_s1 \
  --centroid-bank ../prompt_bank/data/t0_s0 --centroid-split extraction --out results/<T> \
  --stages patch centroids --site-layers 20 --tag <T> --absolute --extra-arms --controls 20 \
  --n-controls 19 --n-shuffles 19 --directions <directions_nothink.npz> --gen-check 60 --damage <N> \
  --meta-out meta_exp<T>.json
```
`patch` is needed for G3; `--meta-out meta_exp<T>.json` names the unedited row the scorer reads; don't use the tag `9`
(it switches on extra generations).

## 1. Validity gates (if one fails, the run is repaired or reported as failed, not scored)

- **G1, behaviour:** unedited far share differs by >= 50 points between high-return prompts with l >= 0.1 and with
  l <= -0.1 (Alan's precondition). The new bank has 54 and 50 such prompts.
- **G2, readout = choice:** on >= 60 prompts (30 whole pairs) x 3 arms (none, text, `replace`), the generated answer
  matches the readout sign on >= 95% of parsed replies. **[OPEN-4]** proposal: also >= 90% of replies parse. Both
  `parsed/n` and `agree/parsed` are reported.
- **G3, positive control:** the all-token donor patch at layer 13 follows the donor on >= 80% of valid prompts (a
  mirror donor exists for 192 of 200 test prompts).
- **G4, fitting data clean:** no test prompt's text (apart from the horizon), pair id or horizon rewrite was used to
  build the centroids or the fitted line (the runner records the count it left out). The fitted directions are
  comparators, not the headline: 7 of the 200 test prompts share their text (apart from the horizon) with prompts
  they were fitted on. They are not refitted; the count is reported next to those arms. The leak can only help them
  steer, so it works against C5, not for it.

## 2. Claims and how each is decided

Each claim gets SUPPORTS / AGAINST / UNDECIDED from the interval, never from the point estimate alone. "Today" = Alan's
earlier data (layer 20, 31 high-return pairs of the old bank's report half); "expected" widths are for the new bank's 70
high-return pairs.

**C1. The centroid edit steers the horizon** (`replace` vs no edit and vs nulls)
- SUPPORTS if follows(replace) - follows(no edit) has lo > 20 points, **and** `replace` beats every null draw in both
  families (p = 0.05 with K = 19).
- AGAINST if hi < 10 points or `replace` does not beat the shuffled-curve median.
- The null families are sized to `moveto`'s step. `replace` also removes the prompt's off-curve residual, so its step
  is probably larger, which makes the null comparison lenient for `replace`. **[OPEN-2]** asked Alan (2026-12-03):
  nulls for `replace` itself (random steps at `replace`'s length; `replace` with shuffled-curve centroids). If added,
  C1 uses them for `replace`. If not, C1 uses the `moveto`-sized families, the report says so, and `moveto`'s own null
  ranks are reported next to it.
- Today: +33.6 [+24.4, +42.7]; beats 9 of 9 in both families. Would pass.

**C2. It is as good as the per-prompt patch** (non-inferiority; the patch is the yardstick)
- SUPPORTS if follows(replace) - follows(own) has lo > -3 points.
- AGAINST if hi < -3 points.
- Today: +0.8 [-0.1, +1.8]. Would pass. Expected width +-0.6.

**C3. It changes the horizon, not a push toward "far"**
- SUPPORTS if both hold:
  (a) low-return prompts, targets that make far fit: far share(replace) - far share(text) has hi < 10 points;
  (b) same-side pairs keep their side: same-side follows(replace) - same-side follows(text) has lo > -5 points.
- AGAINST if (a) lo > 10 points or (b) hi < -5 points.
- Scope of (a): all 22 low-return items have a far delay of 20+ years, so (a) only tests targets at t >= +1.6 (~40
  years and up; 208 counted pairs). This comes from the bank's construction, not the seed; the report says so.
- Today, 14 low-return pairs: (a) replace +3.3 [+0.0, +8.3]; (b) replace -1.5 [-4.5, +0.7]. Would pass. Expected (a)
  width about +-3.3 (22 items).

**C4. The curve beats a straight line (H2)**
- Primary: follows(replace) - follows(fitline), where `fitline` writes the point of the least-squares line through the
  centroids at the same target. Same kind of edit as the headline; position-matched, not size-matched.
- Secondary, reported next to it: follows(moveto) - follows(lineto_m), the line's direction at `moveto`'s step length
  (size-matched).
- Bar: **3 points** (Alan, 2026-12-02). SUPPORTS if the primary's lo > 3; AGAINST if hi < 3; otherwise UNDECIDED. If
  the primary passes and the secondary's lo <= 0, the report says the curve helps but the size of the edit is not
  ruled out as the reason.
- Today: primary +7.2 [+4.1, +10.6]; secondary +5.5 [+3.0, +8.2]. Expected widths +-2.2 and +-1.7; chance of
  clearing 3 if the true gaps are today's: 97% and 80%.
- Why primary = `replace - fitline`: it is about the method the report presents. Decided 2026-12-03, before any test
  prompt was run, knowing both estimates above (v1 had `moveto - lineto_m` as primary, when the headline was open).
- Why 3: about the smallest bar the run resolves reliably, and well above the gap between two arms that do the same
  thing (replace vs the per-prompt patch: 0.8).

**C5. Extraction's fitted directions do not steer the horizon at this site** (descriptive-plus)
- For each fitted direction (caa, caa_near_only, probe, probe_adj; `dirto_*` arms) at the same token and layer, a step
  towards the target at `moveto`'s length prompt by prompt: AGAINST "they steer" if follows - no edit has hi < 10
  points; otherwise report as is. The 7-prompt overlap (G4) is reported next to these arms.

**C6. Unseen horizons** (interpolation)
- Leave-one-out centroids (`loo`): follows(replace) - follows(loo) has hi < 3 points. Descriptive if it fails.

## 3. Always reported, no verdict

- Option order (near first / far first; a gap > 5 points is flagged), regime breakdown.
- Crossing pairs by direction (the target moves the correct answer toward far vs toward near): the new bank has 740
  vs 674 such pairs (the old bank 890 vs 484), so a direction asymmetry would move pooled "follows" by itself.
- Near-ties (|y| < 1 logit) share and follows without them (a claim must hold both ways).
- Agreement with the text rewrite at the same target; logit moved toward the target.
- Damage on task prompts (`DAMAGE_SPEC.md`, `damage.jsonl`); the damage-matched null is not implemented, so not reported.
- Robustness: the claims without the 30 test prompts whose (horizon, far delay) also occurs in `t0_s0`.
- `moveto` and every other arm the run has, with null ranks.
- Not in Friday's command, so only from Alan's earlier data and labelled as such: layer 26, the prose template,
  Qwen3-32B (descriptive; thinking-off precondition not met).

## 4. Thinking-on confirmation (secondary, its own rule)

**[OPEN-5]** run on Friday or not. If run: Alan's experiment-13 rule: the all-token patch at layer 13, sampled
generation, >= 60 prompts from the new bank: SUPPORTS if >= 75% of replies follow the donor **and** >= 75% state the
donor's number. The centroid edit is not expected to survive thinking (it lives at " years", which the reasoning does
not re-read); if run, it is reported without a rule.

## 5. What would change these rules

Only a gate failure (G1-G4), before scoring. Any later change is reported as a deviation with its reason.

## 6. Open before freezing

- **[OPEN-1]** K = 19 or 99 per null family. 19: p floor 0.05, ~1.5 h on one H100. 99: p floor 0.01, ~6-7 h (~$12).
- **[OPEN-2]** nulls for `replace` itself (asked Alan 2026-12-03). C1 is written for both outcomes.
- **[OPEN-3]** the directions file for `dirto_*`, `--damage N`, who launches, on which machine.
- **[OPEN-4]** G2: add ">= 90% of replies parse"?
- **[OPEN-5]** thinking-on confirmation on Friday or not.

## Changes since v1 (2026-12-01)

- Headline arm `replace`; C4 bar 3 points (Alan's answers).
- Test bank named (`t0_eval_s1`): 200 test prompts, 70 high-return pairs (v1 assumed ~100); expected widths updated.
- Analysis subset written as `--subset all`.
- `report_card.py` now also reports crossings by direction, the gates G1-G4 (G2 with `parsed/n`), and a robustness card (`--drop-shared`).
- Fitting data and G4: the centroid filter, and the fitted directions as comparators with the 7-prompt overlap.
- C1: note on null sizing, [OPEN-2].
- C3: scope of the push check (long horizons only).
- C4: primary is now `replace - fitline`, `moveto - lineto_m` secondary, with the reason.
- C5: `trend` dropped (not in the directions file); the four fitted directions named.
- §0: run command, scoring command, multiplicity statement. §3: crossings by direction, robustness without the 30
  shared-(H, D) prompts, what Friday doesn't run.
