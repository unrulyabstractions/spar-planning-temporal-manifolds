# Evaluation inference changes: review before sharing (2026-12-02)

Branch `eval-inference`, from `jared` @ c2eedbf. `jared` moved twice while this was built (7df8b92, then 15e5cce:
the sign-noise peak rule, the qwen8b-steering merge with the prediction-interval p and generation-check readout).
Both were merged into the branch, conflicts resolved as described under "Merges" below, and the result was
fast-forwarded into local `jared`. No PR yet. Spec and decisions: `EvalsInferenceSpec.md` (recommended option
everywhere). This file lists every change, what was checked, what the new sections show on the two runs we have, and
what to look at before this goes to Augusto.

## In one paragraph

`analyze.py` now names one **primary test** per method (meaning against the strictest eligible null family), corrects
across methods with **Holm**, and says whether K is large enough for Holm to reject anything. Every other p is labelled
exploratory. It adds a descriptive **cell breakdown** (regime × H/D bin × label style, beside the null's band) and a
**bootstrap of the strength choice**, fed by a new `calibration_items.npz` from the calibrate stage. The transfer report
gains **bootstrap intervals**, a **Holm-corrected primary test across types × methods**, a paired **prompts − twins**
difference, and a **forest plot** per method. Nothing that existed changes value: on both real runs every pre-existing
key of `report.json` and `transfer_report.json` is identical before and after.

## Changes by file

### `evaluation/nulls.py` (+12)
- `holm(p)`: Holm step-down adjusted p-values (multiply the i-th smallest by m − i + 1, running max, cap at 1).

### `evaluation/analyze.py` (+289 / −35)
Refactors, no change in output:
- `load_arm(out, name)`: the `arms/<sha1>.npz` loader, which was written twice (`arm_results` and a closure in `main`).
- `odd_part(y0, rec)` and `pair_index(items)`: the odd part and the complete verification pairs, moved out of
  `arm_stats` so the cells reuse them.
- `arm_stats(..., switch=True)`: `switch=False` skips the switch-point and plateau fits. Only bootstrap resamples that
  need no switch statistic use it. `SWITCH_STATS` names those outputs (replaces `transfer_eval.SWITCH_KEYS`).
- `arm_results(..., boot_stats=BOOT_STATS)`: which statistics get intervals (default unchanged).

New:
- **Primary test** (D1, D2): `strictest_test(arm_comps)` takes, among the families `compare_to_nulls` already deems
  eligible for the arm, the one with the largest 95th percentile of |null| for meaning. The choice depends on the null
  draws only, never on the arm's statistic. `holm_records(records)` adds `p_holm`, `passes` (α = 0.05), `m`,
  `k_needed = ceil(m/α) − 1` and `k_enough`. `primary_tests(res, comps)` does this for every arm of family `method`.
  Controls, comparisons, prompting and patch arms are not primary. A method with no eligible family is listed as "not
  tested" and is not counted in m.
- **Cells** (D5): `effect_cells(...)`: per method and control, the pair-level meaning ((odd far-first + odd near-first)
  / 2) averaged per regime × H/D bin (< 1/2, 1/2–2, > 2: the plateau thresholds) × label style. Beside it: the
  5th–95th percentile of the same cell over the draws of the arm's primary family, and whether the cell is outside
  that band. `look` = at least 5 pairs and the opposite sign to the arm's overall meaning. No p-values.
- **Strength stability** (D4-B): `strength_stability(out)` reads `calibration_items.npz`, resamples items within
  option order (B = `--boot`), rebuilds each sweep row's order-balanced mean, and reruns `replay_eval.choose_strength`
  with the stage's own rule. Reports the chosen x, the share of resamples that pick it, the share for each x, and the
  5th–95th percentile of the pick (grid values) with the full-sample effect at each. Health per x stays at its
  full-sample value.
- `report.json`: new keys `primary`, `cells`, `strength_stability`. `report.md`: new sections "Primary tests" (before
  the null table), "Where the effect sits: descriptive, no tests" and "Strength stability". The null table is
  retitled "Against the nulls: exploratory (rank p, uncorrected; …)".
- `fmt()` moved here from `transfer_eval.py`, which now uses it.

### `evaluation/replay_eval.py` (+9 / −2)
- `stage_calibrate` keeps the per-item odd arrays that `sweep_point` already returned and saves
  `calibration_items.npz` (x grid, odd [n_x, n_items], healthy, uids, near_first, rule name, target), before
  `calibration.json`, so the completion marker is still written last. Nothing else in the stage changes.

### `evaluation/transfer_eval.py` (+179 / −23)
- `--boot` (default 1000): pair-bootstrap intervals of **meaning and odd only** (`BOOT_STATS`) on T0's grid and each
  type and group. Δlog10 H* is excluded: its fits cost about 9 s per arm and group at B = 1000, roughly an hour on
  the full 19-type set (measured: 27 s for 3 arms on the Qwen3-8B grid).
- `twin_differences(...)`: per twin, the odd effect on the type's own prompt with the **same twin_id and option order**
  minus the odd effect on the twin. The letter part cancels as far as it is the same in both templates. Mean,
  bootstrap interval over twins, and both sides' odd means. Checked on all 10 exported banks: every one of the 320
  twins has a base item with the same option order.
- `transfer_primary(types)`: the primary test of each method on each type's own prompts, Holm across all types ×
  methods. T0's grid keeps its own family (`t0_primary`) and is not pooled into the transfer m.
- `forest_svg(...)`: one dependency-free SVG per method (`transfer_effects_<method>.svg`), types sorted by meaning
  with 95% intervals, T0 as the reference row, and the check set's expectation (text before " (") beside each row.
  Linked from the markdown.
- `transfer_report.md`: new sections "Primary tests: transfer (types × methods)" and "Prompts − twins". Intervals in
  the summary's meaning and odd columns. The null table is retitled exploratory.
- `stage_report(..., boot=1000)`: keyword argument with a default, so existing callers and tests work unchanged.

### Tests
- New `evaluation/test_inference.py` (11 tests): Holm against hand-computed values; the strictest family is the widest
  null even when another family gives a smaller p; `k_needed` and `k_enough`; only methods are primary, and untested
  ones are listed; cells (an opposite-sign cell flagged, the null band equal to the draws' percentiles, null draws get
  no cells); the strength bootstrap (stable pick, borderline pick split between two x, an unhealthy x never picked,
  missing file); `stage_calibrate` with a fake model writes the per-item file and the bootstrap reproduces the stage's
  own choice; the report card has the new sections; the transfer report's twins difference, intervals, Holm across
  two types, and the forest plot.
- `evaluation/test_transfer_eval.py`, **fixture change, no assertion changed**: `grid_items` now gives each item
  `regime` and `label_style`, as every real `items.jsonl` has had since the first runner commit (90a18f3). Without
  them the new cells section could not read the hand-made run in `test_analyze_main_unchanged_on_t0`.
- Mutation check: four deliberate bugs (Holm without the running max, strictest = narrowest null, flipped cell flag,
  twin difference reversed) each fail a new test. Dropping the option-order stratification in the strength bootstrap
  is not caught; it only matters when the two orders have very different item counts.

**Result:** `pytest -q` in `evaluation/`: **234 passed** (223 on `jared` @ 15e5cce, checked on its own tree, + 11
new), mp env, ~30 s.

### Docs
- `evaluation/README.md`: the three analyze additions under the runner section, the transfer additions under the
  transfer section, and the new test file.
- `jared/EvalsInferenceSpec.md`: status set to decided, with the chosen options.

## Checked on the real runs (CPU, copies, the original results untouched)

First old code (c2eedbf) against new code, then again after the merges: `jared` @ 15e5cce against the merged
branch, on copies of `results/qwen8b_quick_20261125/Qwen3-8B__t0_s0__think` and
`results/gemma_quick_20261124/gemma-4-31B-it__t0_s0`, both `report` and the `quick_system_prompt` transfer report:
- Every key `report.json` had before is identical: arms, comparisons, calibration, n0, gencheck, n6, agreement. The
  same holds for `transfer_report.json` with the new `ci` fields removed. `frozen.from` differs only because the copies
  live at different paths.

What the new sections say there. These are quick runs (K = 19, bf16), plumbing rather than evidence:

| run | primary: caa vs | meaning | p | Holm p (m) | K enough | curve-snap |
|---|---|---|---|---|---|---|
| Qwen3-8B T0 | covariance (only family run) | +0.217 | 0.45 | 0.45 (1) | yes (needs 19) | not tested: no eligible null |
| Gemma 4 31B T0 | covariance | +1.539 | 0.30 | 0.30 (1) | yes (needs 19) | not tested: no eligible null |
| Qwen3-8B transfer, system_prompt | covariance | +0.183 [−0.17, +0.61] | 0.65 | 0.65 (1) | yes | not tested |

- **Cells, Qwen3-8B caa (exploratory):** the effect is not uniform. `both`, H/D 1/2–2, letters: +0.90 over 16 pairs,
  the only cell outside the covariance band ([−0.62, +0.39]). Two `near_only` digit cells go the other way (−0.13
  over 18 pairs, −0.26 over 9) and are flagged `look`. Letters vs digits is worth a look against the C1 letter part
  (+9.8 overall on this run).
- **Strength stability:** "not available" on both runs, because they predate `calibration_items.npz`. The next
  calibrate run will have it.
- **Transfer intervals:** on system_prompt, caa's meaning interval [−0.17, +0.61] includes 0. The prompting arms'
  intervals do not (disposition +1.68 [+1.23, +2.10]).
- **Prompts − twins:** not shown on real data. The only transfer set that has been run (`quick_system_prompt`) has
  no twins. The pilot (`pilot_3types`) has them.

## Merges

- **7df8b92** (sign-noise `peak` rule, 23de16c): no conflicts. One integration fix, item 1 below.
- **15e5cce** (qwen8b-steering merge): conflicts in `analyze.py`, `nulls.py` and `transfer_eval.py`, all of them two
  independent additions at the same place. Resolved by keeping both sides:
  - `analyze.py`: their `switch_stats()` and their "no switch point without a stated horizon" guard, inside my
    `arm_stats(..., switch=True)` (which keeps `odd_part` and `pair_index`). Their `gencheck_results` and
    `comparison_rows`, and my primary, cells and stability functions, are all kept. `main` writes all new keys of both
    (`gencheck_y` and `primary`, `cells`, `strength_stability`) and uses their `comparison_rows` for the null table,
    whose title now says "exploratory, uncorrected" and keeps their PI p column.
  - Their no-horizon twins can have `h_over_far_delay` None, so `hd_bin` now gives those items a "no horizon" cell
    instead of failing.
  - `nulls.py`: both `holm` and their `prediction_interval_p`. `transfer_eval.py`: both `--boot` and their `--write-span`,
    `--patch*` and `--tf32` options.
  - After the merge: 234 tests pass, and the comparison on the real runs above was repeated against 15e5cce with the
    same result.

## Before sharing: things to decide or know

1. **Merged with the sign-noise work (done).** While this was being built, `jared` gained 23de16c ("calib-rule peak
   ignores signs within noise"). In it, `choose_strength`'s `peak` rule reads `mean_odd_se` from each row. After
   merging `jared` into this branch (no conflicts), `test_calibrate_saves_the_per_item_sweep` failed with that
   KeyError, as expected. Fixed: `strength_stability`'s rows now carry
   `"mean_odd_se": rv.order_balanced_se(...)`. New test `test_strength_stability_peak_rule_ignores_a_noise_sign_at_small_x`:
   with no real effect at the smallest x, `peak` still picks the right x in ≥ 90% of resamples. On the test's data it
   is 198 of 200. The other 2 come from the rule itself: a noise mean beyond SIGN_Z = 2 standard errors still counts as
   a sign, about 2.5% of the time on the negative side. If the standard error is ignored, the test fails (checked).
   Worth knowing when reading the stability numbers: at SIGN_Z = 2, a pure-noise first x will now and then decide the
   sign.
2. **Which p the primary test uses.** 15e5cce added `p_pi`, a one-sided prediction-interval p on *signed* effects
   (t with K − 1 df), next to the rank p in every comparison. That is option D2-C of the spec. It can go below
   1/(K + 1) if the null draws are roughly normal. The primary test here still uses the rank p, as decided. Switching
   it to `p_pi` would ease the K problem (item 4) and settle the sign question (next item), at the cost of assuming
   normal nulls. That is one line in `strictest_test` and worth deciding before the full transfer run.
3. **`rank_p` is one-sided in an unusual way (unchanged here).** It compares the method's *signed* statistic with the
   *absolute* null draws, so a method that steers strongly toward "near" gets p = 1. Qwen3-8B's curve-snap
   (meaning −0.35, interval excluding 0) would be "not significant" whatever K is. The design doc (§6.4) doesn't fix
   the direction. Either pre-register the sign (one-sided, signed null) or use |stat| (two-sided).
4. **Curve methods have no primary test** in these runs, because no shuffled-refit family was run (`--arms caa
   curve-snap covariance`). Push nulls are correctly not applied to curves. To test a curve, run `shuffled:<curve>`.
5. **K for the full transfer set.** With 19 types × 2 methods, m = 38, and Holm needs K ≥ 759 for any rejection. At
   K = 19 the full run can't pass a single primary test, and the report says so in the "K enough" column. Either
   raise K for the confirm-stage methods only, or pre-register fewer transfer tests (e.g. the screen winner alone,
   m = 19, K ≥ 379).
6. **Not done from the spec:** strength stability for `screen.py`'s choice (the screen does not save per-item sweep
   values; the current confirm path uses it). Cells in the transfer report (T0 only for now). Bootstrapping label mass
   for health.
7. **Primary = methods only.** The `choice` positive control is not primary. `diagnose.py` section E still checks that
   it beats every null.

## Addendum, later on 2026-12-02: Augusto's work merged, his pass rule adopted

Branch `worktree-augusto-merge` = `origin/merge-full` (another session's integration: `jared-merge`'s experiments,
the voted defaults, Augusto's PR 28 `d128531`) + local `jared` + Augusto's `main_experiment/` (`264a607`, from
`origin/main-exp-analysis`, no conflicts).

**Merge conflicts** (`analyze.py`, `nulls.py`, `transfer_eval.py`): `merge-full`'s side kept everywhere (Augusto's PI p
with rank p's sidedness, so items 2 and 3 above are settled; `--write-span` with no default). One fix on top:
`merge-full` had dropped the "no horizon" H/D bin, which crashes on the no-horizon twins; restored, with a test. That
bug is still on `merge-full`.

**Pass rule changed** (spec D1 amended to C, Augusto's `evaluation_design` §11.1). A method passes only if:
1. its meaning beats both covariance and its own label-shuffled refits (p = the larger rank p, Holm across methods);
2. the pair-bootstrap interval of meaning(method) − meaning(reward) is above 0;
3. its meaning interval's lower end exceeds `--min-effect` (0 until agreed with Augusto).
It reads generation when the generation check ran both null families on the method, else the replay (provisional with
thinking on). `transfer_eval` uses the same rule on the replay. `replay_eval`'s generation check now labels `reward`
and `choice` as controls (it labelled them methods); `analyze` corrects old traces the same way.

**Tests:** 287 pass. Three old assertions encoded the replaced rule ("primary family = isotropic") and now assert the
new one; 7 new tests; 4 mutations (min p for max p, reward labelled a method, difference sign flipped, min-effect
ignored) each fail a test. `write_out` (test_transfer_eval) gained optional `null_families` and `controls`; its
defaults are unchanged.

**On the real runs** (Qwen3-8B, Gemma copies): both methods now read "not tested (not run: shuffled:…)": neither quick
run has shuffled refits or the reward arm, so nothing in them can pass the new rule. The transfer report was checked on
fixtures only (no real transfer output in the current layout).
