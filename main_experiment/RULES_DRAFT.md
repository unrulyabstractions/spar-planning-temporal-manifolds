# Main experiment: rules written before the run (DRAFT, 2026-12-01)

Status: **draft for the team to edit**, not agreed. Two blanks need Alan (marked **[A2]** and **[A6]**, the
question numbers in our plan). Once agreed, freeze this file with the commit hash of `report_card.py` and the
fresh bank's seed *before* any test prompt is run.

Everything below is scored by `report_card.py` (same "follows" definition as Alan's `analyze2.py`). The numbers it
gives on Alan's data are in `reports/gemma_9a_L20.md`; the sample-size reasoning behind the bars is in
`reports/sample_size.md`.

## 0. Fixed before the run

| Item | Value |
|---|---|
| Model, mode | Gemma 4 31B it, thinking off, bf16 (fp32 does not fit one 80 GB GPU) |
| Readout | y = logit(far label) - logit(near label) after "I choose:", one forward pass |
| Test prompts | fresh T0 bank, new seed (Jared), never used to fit or choose anything; ~300-400 prompts, both option orders |
| Analysis subset | all high-return prompts of the fresh bank (r* >= 0.10); low-return (r* < 0.07) only for the push check |
| Fitting data | centroids, line, directions from prompts outside the test bank (the extraction split or a separate rewrite set) |
| Edit site | the last horizon token (" years") at layer 20 for the centroid arms; all horizon tokens at layer 13 for the donor patch |
| Targets | 25 absolute horizons, log10(years) = -0.2 to +2.2 in steps of 0.1 (Alan's 9a grid) |
| Counted pairs | (prompt, target) with \|t - log10(far delay)\| >= 0.2 decades |
| Intervals | 95%, bootstrap over prompt pairs (both orders together), B = 2000, seed 0 |
| Nulls | K = 19 size-matched random steps and K = 19 shuffled-horizon curves, seeds fixed in advance (p floor 0.05) |
| Headline arm | **[A2]**: `replace` or `moveto` (both are run and reported; only one carries the claim) |

## 1. Validity gates (if one fails, the run is repaired or reported as failed, not scored)

- **G1, behaviour:** unedited far share differs by >= 50 points between high-return prompts with l >= 0.1 and with
  l <= -0.1 (Alan's precondition).
- **G2, readout = choice:** on a subset of >= 60 prompts x 3 arms (none, text, headline), the generated answer matches the
  readout sign on >= 95%.
- **G3, positive control:** the all-token donor patch at layer 13 follows the donor on >= 80% of valid prompts.
- **G4, fitting data clean:** no test prompt's text, pair id or horizon rewrite was used to build centroids/lines.

## 2. Claims and how each is decided

Each claim gets SUPPORTS / AGAINST / UNDECIDED from the interval, never from the point estimate alone.

**C1. The centroid edit steers the horizon** (headline arm vs no edit and vs nulls)
- SUPPORTS if follows(arm) - follows(no edit) has lo > 20 points, **and** the arm beats every null draw in both
  families (p = 0.05 with K = 19).
- AGAINST if hi < 10 points or the arm does not beat the shuffled-curve median.
- Today (Alan's data, layer 20): +33.6 [+24.4, +42.7]; beats 9 of 9 in both families. Would pass.

**C2. It is as good as the per-prompt patch** (non-inferiority; the patch is the yardstick)
- SUPPORTS if follows(arm) - follows(own) has lo > -3 points.
- AGAINST if hi < -3 points.
- Today: replace +0.8 [-0.1, +1.8]. Would pass. (Expected width with 100 pairs: +-0.5.)

**C3. It changes the horizon, not a push toward "far"**
- SUPPORTS if both hold:
  (a) low-return prompts, targets that make far fit: far share(arm) - far share(text) has hi < 10 points;
  (b) same-side pairs keep their side: same-side follows(arm) - same-side follows(text) has lo > -5 points.
- AGAINST if (a) lo > 10 points or (b) hi < -5 points.
- Today, 14 low-return pairs: (a) replace +3.3 [+0.0, +8.3], moveto +3.3 [+0.0, +10.5]; (b) replace -1.5
  [-4.5, +0.7], moveto -1.0 [-3.3, +1.0]. `replace` would pass; `moveto` would be UNDECIDED on (a) only because the
  low-return sample is small. With a bank ~3x larger the (a) interval is about +-2.5.

**C4. The curve beats a straight line (H2)**
- Statistic: follows(moveto) - follows(size-matched line `lineto_m`). Secondary: replace - fitted line.
- Bar **[A6]**: we suggest **3 points** (see why below). SUPPORTS if lo > bar; AGAINST if hi < bar; otherwise
  UNDECIDED.
- Today: +5.5 [+3.0, +8.2] on 31 pairs. With 100 high-return pairs the interval is about +-1.4, so if the true gap is
  5.5 a 3-point bar is cleared 93% of the time, a 5-point bar only 10%, and the old 10-point bar never.
- Why 3: with ~100 high-return pairs the run resolves about +-1.4 points, so 3 is about the smallest bar it can
  clear reliably, and it is well above the gap between two arms that do the same thing (replace vs the per-prompt
  patch: 0.8). If the team wants "the curve matters a lot", pick 5 and expect UNDECIDED.

**C5. Extraction's fitted directions do not steer the horizon at this site** (descriptive-plus)
- For each fitted direction (CAA, probe, trend) at the same token and layer, at a size matched to the centroid edit's
  mean step: AGAINST "they steer" if follows - no edit has hi < 10 points; otherwise report as is.

**C6. Unseen horizons** (interpolation)
- Leave-one-out centroids (`loo`): follows(replace) - follows(loo) has hi < 3 points. Descriptive if it fails.

## 3. Always reported, no verdict

Option order (near first / far first; a gap > 5 points is flagged), regime breakdown, near-ties (|y| < 1 logit) share
and follows without them (a claim must hold both ways), agreement with the text rewrite, logit moved toward the
target, damage measures (`DAMAGE_SPEC.md`), the layer-26 arms, prose template, Qwen3-32B (descriptive, precondition
not met).

## 4. Thinking-on confirmation (secondary, its own rule)

Alan's experiment 13 rule: the all-token patch at layer 13, sampled generation, >= 60 prompts from the fresh bank:
SUPPORTS if >= 75% of replies follow the donor **and** >= 75% state the donor's number. The centroid edit is not
expected to survive thinking (it lives at " years", which the reasoning does not re-read); if run, it is reported
without a rule.

## 5. What would change these rules

Only a gate failure (G1-G4), before scoring. Any later change is reported as a deviation with its reason.
