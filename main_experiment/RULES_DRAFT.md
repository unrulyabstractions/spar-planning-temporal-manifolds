# Main experiment: rules written before the run (v3, FROZEN 2026-12-04)

Status: **frozen 2026-12-04, while the run was going and before anyone had seen any of its output.** The run was
launched by Alan by 10:44 (-03, his Slack message) with `steering/steer_horizon.py` at main `abcaaf5` (PR #31); scoring is
`report_card.py` as of this commit (PR #32 merged). All open items of v2 were closed by Alan's answers on 2026-12-04
(§6). Any later change is a deviation, reported with its reason (§5). Changes since v1 and v2 are listed at the end.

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
| Nulls | K = 19 per family, seeds fixed in the code (p floor 0.05). For `replace`: random directions at the length of `replace`'s own step, prompt by prompt (`randrep`), and `replace` with a shuffled-horizon curve's centroid (`shufrep`) (PR #31). For `moveto`: the same at `moveto`'s step (`randto`, `shufto`). The meta records the mean step of `replace` and `moveto` per target; both are reported |
| Headline arm | `replace` (the centroid written in place of the activation). `moveto` is run and reported; `replace` carries the claims (Alan, 2026-12-02) |
| Multiple claims | no correction across C1-C6: each claim has its own bar, fixed here. Said so in the report |
| Run command | `steering/steer_horizon.py` on main `abcaaf5` (PRs #29, #31), below; Alan launches on one H100 (vast.ai) and copies the run folder to the bucket. Directions: `directions_nothink.npz`, sha256 `0ff39b44…` (the file the earlier runs used; checksums in PR #33), in the run folder's `inputs/`. Centroid stage about 579k prompt passes (~3.8 h, estimate) |
| Scoring | `report_card.py results/<T> --exp <T> --layer 20 --subset all --out reports/main_<T>`; robustness card (§3): the same plus `--drop-shared ../prompt_bank/data/t0_eval_s1 ../prompt_bank/data/t0_s0`. The card also prints the gates G1-G4 it can read from the run's files |

```
python -u steer_horizon.py --model google/gemma-4-31B-it --bank ../prompt_bank/data/t0_eval_s1 \
  --centroid-bank ../prompt_bank/data/t0_s0 --centroid-split extraction --out results/<T> \
  --stages patch centroids --site-layers 20 --tag <T> --absolute --extra-arms --controls 20 \
  --n-controls 19 --n-shuffles 19 --directions <run folder>/inputs/directions_nothink.npz --gen-check 60 --damage 60 \
  --damage-batch 4 --meta-out meta_exp<T>.json
```
`patch` is needed for G3; `--meta-out meta_exp<T>.json` names the unedited row the scorer reads; don't use the tag `9`
(it switches on extra generations).

## 1. Validity gates (if one fails, the run is repaired or reported as failed, not scored)

- **G1, behaviour:** unedited far share differs by >= 50 points between high-return prompts with l >= 0.1 and with
  l <= -0.1 (Alan's precondition). The new bank has 54 and 50 such prompts.
- **G2, readout = choice:** on >= 60 prompts (30 whole pairs), for **each** of the 3 arms (none, text, `replace`;
  text and `replace` pooled over their 5 checked targets), the generated answer matches the readout sign on >= 95% of
  parsed replies **and** >= 90% of replies parse. Both `parsed/n` and `agree/parsed` are reported per arm.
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
- SUPPORTS if follows(replace) - follows(no edit) has lo > 20 points, **and** `replace` beats every draw of `randrep`
  and of `shufrep` (p = 0.05 with K = 19).
- AGAINST if hi < 10 points or `replace` does not beat the median of `shufrep`.
- `moveto`'s ranks against `randto` and `shufto` are reported next to it, with the mean step of each arm.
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
- Near-ties (|y| < 1 logit): their share, and every claim's statistic computed a second way with a near-tie counted
  as not following (and as not far in C3(a)), so every arm and null keeps the same pairs. A claim must pass both ways.
- Agreement with the text rewrite at the same target; logit moved toward the target.
- Damage on task prompts (`DAMAGE_SPEC.md`, `damage.jsonl`); the damage-matched null is not implemented, so not reported.
- Robustness: the claims without the 30 test prompts whose (horizon, far delay) also occurs in `t0_s0`.
- `moveto` and every other arm the run has, with null ranks.
- Not in Friday's command, so only from Alan's earlier data and labelled as such: layer 26, the prose template,
  Qwen3-32B (descriptive; thinking-off precondition not met).

## 4. Thinking-on confirmation (secondary, its own rule)

**Not run on Friday** (decided 2026-12-04); may be run later as exploratory. If run: Alan's experiment-13 rule: the all-token patch at layer 13, sampled
generation, >= 60 prompts from the new bank: SUPPORTS if >= 75% of replies follow the donor **and** >= 75% state the
donor's number. The centroid edit is not expected to survive thinking (it lives at " years", which the reasoning does
not re-read); if run, it is reported without a rule.

## 5. What would change these rules

Only a gate failure (G1-G4), before scoring. Any later change is reported as a deviation with its reason.

## 6. Closed before freezing (answers 2026-12-04, Alan, Slack)

- [OPEN-1] K = 19 per null family.
- [OPEN-2] nulls sized to `replace` added (`randrep`, `shufrep`, PR #31); C1 uses them.
- [OPEN-3] `directions_nothink.npz` (`0ff39b44…`), `--damage 60 --damage-batch 4`; Alan launches on one H100.
- [OPEN-4] G2 also requires >= 90% of replies to parse, per arm.
- [OPEN-5] no thinking-on confirmation on Friday.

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

## Changes since v2 (2026-12-04, frozen)

- [OPEN-1..5] closed (§6). C1 ranks `replace` against nulls sized to `replace` (`randrep`, `shufrep`).
- G2 per arm (none, text, `replace`), each >= 95% agree and >= 90% parsed (it was one pooled share).
- Near-ties: counted as not following in the second computation of every statistic, instead of dropped per arm.
- Run command: `--damage 60 --damage-batch 4`, the directions file in `inputs/`; runner commit `abcaaf5`.
- Frozen after launch but before any output was seen (the run was going by 10:44; this commit is later).
