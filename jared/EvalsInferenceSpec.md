# Evaluation inference: primary tests, transfer summary, where effects sit, strength stability

**Status:** decided 2026-12-02: D0-A, D1-C (amended the same day to Augusto's two-null rule, see D1), D2-A, D3-A, D4-B, D5-A. Built on
branch `eval-inference`; what changed and what was checked: `EvalsInferenceChanges_2026-12-02.md`. Touches `../evaluation/analyze.py`,
`../evaluation/transfer_eval.py`, and (D4 option B) `replay_eval.py`'s calibrate / `screen.py`'s sweep.
Everything except D4-A is CPU post-processing of files the runs already write.

## Why

What `analyze.py` and `transfer_eval.py` can't do now (as of `jared` @ c2eedbf):

1. **Multiple comparisons outside the confirm run.** The T0 confirm run is already a single pre-registered test
   (`autoresearch/GOALS_2026-11-27.md`, Design: one winner, K = 19 covariance nulls). But `report.md` ranks every arm
   against every null family on two statistics, and the transfer report does the same per type on three, with
   no test marked as primary and no correction. Example: the pilot has 3 types × ~4 methods × ~6 families × 3
   statistics ≈ 200 rank p-values, so about 10 fall under 0.05 by chance.
2. **The rank-p floor.** p = (1 + #{|null| ≥ stat}) / (K + 1), so K = 19 can't give p below 0.05. A confirm
   pass is therefore always borderline, and it can't survive any correction across types. Holm or Bonferroni over m tests at
   α = 0.05 need K ≥ 20m − 1 (19 types: K ≥ 379).
3. **No summary across types.** The transfer report has one row per type and group, with no intervals (the transfer stage calls
   `arm_results` without `boot`), no prompts-minus-twins difference, and no pooled or between-type view.
4. **No breakdown of where an effect is.** Every statistic is one mean over the grid. Nothing shows whether a method, or
   a null, moves `near_only` or `both` items, low or high H/D, or one label style or reward multiplier.
5. **One strength estimate.** Calibration uses fold 0 only (`--calib-fold 0`), and the screen picks strength on ~30
   held-out items. Nobody knows how much the chosen x would move with other data, and the bootstrap intervals
   don't include that variation.

Not covered here: confounds C3, C5 and C7, and the replay vs generation readout. The 28 Nov patching result suggests that
holding the reasoning fixed understates effects (`patch:text`: meaning +0.52, Δlog10 H* 0.00).

## Decisions

### D0. Where it goes
- **A (recommended): in `evaluation/`** as a PR for Augusto. Any run that writes replay_eval's `arms/*.npz` and
  `items.jsonl` gets it.
- **B: in the autoresearch analysis scripts** (`scratch/analyze_think_steer.py` and others in the `qwen8b-steering`
  worktree). That's where the current generation-readout rounds are analysed.
- **Trade-off:** A fixes the shared pipeline but doesn't reach the round-3 generation results unless they are written
  in replay_eval's format (not checked). B helps the current work, but in code only you use.

### D1. What the primary test is
Every report marks one test per method as primary and labels everything else **exploratory (uncorrected)**.
- **A (recommended):** statistic `meaning`; null = the **strictest family the method is eligible for**, i.e. the one with the
  largest p95 |null|. Covariance or N6 for a push method, the label-shuffled refit for a curve.
- **B:** a fixed family (covariance) for every method. Simpler and comparable across methods, but a method can pass a
  weak null that a matched one would fail.
- **C:** require every eligible family to pass (intersection–union, i.e. max p). This needs no correction across
  families and is the most conservative. Max p is already in the transfer table, but nothing treats it as the test.
- **Trade-off:** A and C protect against "beats the easy null only". B is easiest to explain. C costs the most power.
- **Amended 2026-12-02: C, as Augusto proposed** (`evaluation_design/README.md` §11.1; `main_experiment/RULES_DRAFT.md`
  C1 has the same two-family rule). A depended on the draws to pick the family, and the two families rule out different
  things: covariance asks whether any direction of that size would do it, the shuffled refit whether the CAA recipe
  would do it without the horizon labels. The required families are fixed (covariance and `shuffled:<method>`; a curve:
  its shuffled curves), p = the larger rank p, and the method must also beat the **reward control** (paired
  meaning difference, interval above 0) and clear a **minimum effect** (meaning interval's lower end; the bar is
  to agree with Augusto, 0 until then). Read on **generation** where the generation check ran both families, else on
  the replay (provisional with thinking on). Cost: shuffled refits and the reward arm in every run; each family needs
  K ≥ 20m − 1 for m methods.

### D2. The multiplicity correction and K
Over the primary tests only, m = methods × types; the confirm run alone has m = 1.
- **A (recommended): Holm** at family-wise α = 0.05, raising K to fit m. Cost grows linearly with K (K = 99 is 5×
  the confirm's 19 draws).
- **B: Benjamini–Hochberg FDR.** It is more powerful when many types transfer. Its smallest threshold is still α/m, so it
  has the same need for a large K.
- **C: a parametric tail.** Compute z = (stat − mean null) / sd null and take a normal p, which goes below 1/(K+1) with K = 19.
  This assumes the null is Gaussian. Check that first on the existing K = 99 draws (a QQ plot and a Shapiro test in the report).
- **D: one pooled transfer test** (mean meaning across types against the same pooled nulls). Then m = 1 and K = 19
  is enough, but it can't say which types transfer.
- **Trade-off:** compute (A) vs a distributional assumption (C) vs resolution (D). D plus per-type results labelled
  exploratory is the cheapest honest option for the 3-type pilot.

### D3. The summary across types (transfer report)
- **A (recommended): per type**, meaning with a pair-bootstrap 95% interval, and **prompts − twins** on items
  that have a twin, paired, with its own interval. Twins exist only for the first 10 items per regime, so about 20
  per type in the pilot and the difference intervals will be wide. Add one plot: types sorted by effect, with the
  expectation from the check set marked.
- **B: A plus a random-effects pool** (mean effect and between-type spread τ, DerSimonian–Laird). This is meaningful
  with the 19 types, not with 3.
- **C: B plus regression** of effect on the unsteered accuracy and label mass of each type, to tell "doesn't transfer"
  apart from "the model was already unreliable here". With 19 points, that allows 1–2 predictors at most.
- **Trade-off:** each step adds interpretation and also adds statistics nobody has pre-registered. I'd build A now and
  add B when the full set runs.

### D4. How stable the strength is
- **A: rotate calibration over all 5 folds** (CAA refit and sweep per fold). That gives the spread of x across folds,
  and the confirm can be rerun at the fold-min and fold-max x. It costs about 5× the calibrate stage in GPU time.
- **B (recommended): bootstrap the choice.** Resample the held-out items of the sweep, rerun `choose_strength`
  on each resample, and report how often each grid x wins and the effect at the 5th and 95th percentile x. This is
  CPU-only if the sweep saves per-item odd values (it may only save means; to check). It also works for
  `screen.py`'s choice.
- **Trade-off:** B misses the variance from refitting the direction, which A captures. B is free, though, and if B already shows
  the choice is unstable, A isn't needed to conclude that.

### D5. Where effects sit (report-only, like `diagnose.py`)
For each reported arm, the odd effect in each cell of: regime × H/D bin (< 1/2, 1/2–2, > 2) × label style, with
option order kept balanced. Beside each cell goes the null distribution's 5th–95th percentile in the same cell.
`items.jsonl` already carries regime, H/D, label style, option order and reward multiplier, so this needs no GPU.
- **A (recommended): descriptive only.** No p-values per cell, and flags only where the method's sign is opposite in a cell
  with ≥ 10 items.
- **B: tested per cell.** This adds dozens of tests and conflicts with D1–D2.
- **Trade-off:** A answers "where" without adding to the multiplicity problem. Small cells, though, will look noisy.

## Tasks (after decisions)
1. `analyze.py`: primary test (D1), correction and the K check (D2), cells (D5). Tests on hand-made arm results.
2. `transfer_eval.py`: bootstrap per type, prompts − twins, the plot (D3).
3. Strength bootstrap (D4-B), after checking what the sweep saves.
4. Re-run the reports on the existing Qwen3-8B and Gemma outputs (CPU) and diff them against the current reports.
