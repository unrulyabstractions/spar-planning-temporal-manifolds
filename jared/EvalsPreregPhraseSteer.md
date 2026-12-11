# Pre-registration: a horizon direction learned on numbers steers horizons stated without a number

**Status:** pre-registered 2026-12-02, **run 2026-12-09, not replicated, see `autoresearch/phrase_steer_results/`**. Written before any confirmatory data exists, to be run once
when the evaluation is finalized. Discovery: `autoresearch/REPORT_2026-12-02.md` (round 5), with rounds 3–4
(`REPORT_2026-11-30c.md`, `REPORT_2026-12-01.md`) for context.

**Rule: no more exploratory runs of this push.** The discovery items (T0 verification offset 0, the 24 pairs in
`prompt_bank/data/t0_s0_nohorizon/manifest.json`) are spent. Don't re-run, re-tune or extend the trend push on them, or
on anything listed under "Confirmatory items", before the run below. A change to anything frozen here makes the
result exploratory, and the report has to say so.

## What discovery found (exploratory, one look, 2 nulls)

- **Explicit numbers.** Pushing `trend` at the horizon's last token (x = 1.0) did nothing on explicit-number
  horizons: odd y −0.07 [−1.08, +1.14], 48 items, the same as 2 covariance-matched random directions.
- **Life events.** The same push on the same scenarios, with the horizon restated as a life event ("until your
  newborn child starts kindergarten"), moved the choice:
  - odd y +2.25 [+1.00, +3.58], 40 items;
  - paired against each null: +2.70 [+1.28, +4.17] and +2.11 [+0.32, +4.16].
- **Weaknesses:**
  - Only 2 nulls (rank p floor 1/3), one strength, one layer, one template.
  - The life-event run was added after the explicit gate had failed (the spec said to skip it).
  - So the +2.25 is likely an overestimate (winner's curse). This plan is powered for half of it.

## Hypotheses

- **H1 (primary).** On life-event ("implied") horizons, pushing `trend` at the phrase's last token moves the choice
  in the push's direction, beyond covariance-matched random directions of the same size.
- **H2 (secondary).** On the same scenarios with explicit numbers, the push does not beat the nulls. It is reported
  with H1 as the contrast (H1 effect − H2 effect, paired by scenario). H2 alone is not a test of "no effect".
- **H3 (secondary).** H1 on vague horizons ("the short term" / "the long term"), the same items. Not run in
  discovery.
- **H4 (exploratory).** H1 on the eval bank's no-number types: `implicit_concrete` (type 5) and `implicit_vague`
  (type 6, `EvalsPromptTypes.md`), each against its explicit twin. Reported, not tested, unless the final eval has
  ≥ 55 pairs per type.

## Frozen (change any of these and the run is exploratory)

- **Model and decoding.**
  - Qwen3-8B, thinking on, greedy regenerated reasoning, 4096-token cap, force-close and answer (`force_close`).
  - fp32 scoring with tf32, as in rounds 1–5: `replay_eval.py items calibrate gencheck --replay-dtype float32 --tf32
    --gen-greedy`.
- **Direction.** `jared/autoresearch/scratch/trend_L16.npz`, sha256
  `0a4ebd079ae8e22c55d36ccd4f16957ba4af365d02d3ffa3f8c2f24feb0a87fa`.
  - It is the covariance of the L16 state at the unit token with log10 years over T0's 192 extraction prompts, from
    `shared_direction.py fit`, unit-normalized.
  - It is bundled at the CAA bundle's typical norm (`shared_direction.py bundle`).
  - Don't refit it, even on more data.
- **Push.** Layer 16, `trend@horizon_last=1.0` (x · typical_norm · u at the horizon's last token only, prefill
  only), both signs.
- **Nulls.** `covariance[0]` … `covariance[8]` (K = 9) from the shared draws at L16 `horizon_last`, same span and x.
- **Items** (H1–H3). The implied, explicit and vague banks are built by `jared/autoresearch/scratch/implied.py`
  (sha256 `bbc91bb6c92368719effb37397f5c96b094421049cb784f1cf06a323877c8c7a`). It uses `implied_rung` with MARGIN
  1.25 and DURATION_YEARS as they are now, and the template "CONSTRAINT: You must select the option that provides the
  greatest benefit for this time horizon: {phrase}."
  - It is applied to the confirmatory pairs below. `implied.py banks` builds offset 0 only, so it needs a `--pairs`
    option or equivalent. Adding that is a code change, not a design change.

## Confirmatory items

- **Which pairs.** T0 (`prompt_bank/data/t0_s0`) verification pairs **not** in offset 0: 76 pairs, 152 items.
  - Every one has an interior life-event rung.
  - Correct answers: 84 far, 68 near.
  - The rule is deterministic: every verification `pair_id` not in `t0_s0_nohorizon/manifest.json`'s `pairs`.
- **What touched them before.** As of 2026-12-02 none had been run with implied or vague phrasing or any trend push.
  - 24 of them (offset 1) appear in round 1's explicit runs (`results/th/think/on/*_o1`). That is harmless for H1
    and H3, and fine for H2, since no trend push was run there.
- **Noops.** Each condition needs its own noop on these items (none exist for implied or vague; explicit only for
  offset 1).

## Analysis (fixed now)

Statistic: odd y = (y₊ − y₋)/2 per item, mean over **all traces** (force-closed included, as in discovery).
"Natural" traces are reported as a secondary column.

**H1 passes only if both hold** (an intersection, the conservative choice of `EvalsInferenceSpec.md` D1-C):
1. **Against the null directions.** `nulls.prediction_interval_p(trend odd y, the 9 nulls' odd y)` < 0.05, one-sided,
   t with 8 df. Rank p is reported too (its floor is 0.1 with K = 9).
2. **Against the nulls item by item.** The 95% pair bootstrap (2000 resamples, pairs resampled, as
   `scratch/shared_direction.py` `pair_ci`) of the per-item difference trend − mean of the 9 nulls has its lower
   bound > 0.

**Multiplicity.** H1 alone is the confirmatory test, at α = 0.05. H2 and H3 are secondary: Holm over the two at α =
0.05, with the same two conditions, reported as secondary. H4 is exploratory.

**Damage check (reported, does not gate).**
- Paired dy against the noop per sign, on items natural in both: a directional effect moves the two signs
  oppositely.
- Forced rate per sign.

## Power and cost

- **Power.**
  - Discovery: per-pair sd of (trend − mean null) = 3.57 logit over 20 pairs.
  - At half the discovery effect (1.2), 80% power one-sided at 0.05 needs 55 pairs. The 76 give about 90%.
  - At a third of it (0.8), 76 pairs give about 50%, so a null at that size would be inconclusive, not negative.
- **Cost** (A100 80 GB, ~$1.12/hr; one sign of one arm on 152 items ≈ 13 min, from 4.2 min per 48):

  | Hypothesis | Runs (sign-runs) | Time | Cost |
  |---|---|---|---|
  | H1 | noop + trend + 9 nulls (21) | ≈ 4.6 h | ≈ $5.4 |
  | H2 | explicit noop + trend + the same 9 nulls (21) | ≈ 4.6 h | ≈ $5.4 |
  | H3 | as H2 | ≈ 4.6 h | ≈ $5.4 |

  - All three: about $16 (+ setup).
  - If cut, the order is H1, then H2, then H3. Not running one is recorded as not run, not as failed.
- The run uses `box_think_steer5.sh`'s stages with K = 9 and no gate, under `box_genpatch_job.sh`'s on-box deadline.

## Reading the outcome

- **H1 passes, H2 doesn't.** The read-out direction is causal for horizons the model must estimate, not for
  numbers it can restate. That is the round-5 claim, confirmed.
- **H1 fails.** The discovery result was a fluke or a small-sample artifact. Report it as not replicated, with the
  estimate and its CI.
- **H1 and H2 both pass.** The push works on numbers too on these items. Discovery's explicit null was an
  offset-0 artifact.
