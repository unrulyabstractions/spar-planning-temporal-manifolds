# E24 results: steering an unstated horizon across 8 options (2026-12-03)

Spec: `Steer8NoHorizonSpec.md`. Script: `autoresearch/scratch/steer8_nohorizon.py` (tests:
`tests/test_steer8_nohorizon.py`). Driver: `autoresearch/box_steer8.sh` via `launch_steer8.sh`, under
`box_genpatch_job.sh`. Outputs: `~/SPAR/results/s8/steer8/` (`report.md` and one `<arm>.jsonl` per arm, with the
traces).

Run: one A100 80 GB, box s8, 2026-12-03 05:55–06:45 UTC, at $1.175/hr, about $1.3. Rebuild the tables with
`python steer8_nohorizon.py report --out ~/SPAR/results/s8/steer8`.

## Answer

**No. The push does not walk the choice across the 8 options.** In the range where the model still works, `trend`
moves the mean choice by no more than a random direction of the same size does.

At the strength where it does change things (x = ±1.0, every prompt token), it rescales how the model reads the
options' delays: − turns years into days, + turns months into years. It does not shift a horizon against fixed delays,
and since all 8 delays rescale together, the ranking of the options stays put.

## Part A: thinking off (forward pass, 48 items)

- **The push breaks the model beyond |x| ≈ 0.2, whatever the direction.** Label mass is the 8 answer labels' share
  of the softmax at the answer slot. It is 0.65 with no push, and about 0 at |x| ≥ 0.3 for trend and all 3 nulls.
  - Pushing every prompt token is far stronger than round 5's single-token push: x = 1.0 there was harmless.
  - So only |x| ≤ 0.1 (0.2 at a stretch) is readable.
- **Within that range, trend is no different from the nulls.**

  | x | E[rank], trend | nulls 0/1/2 |
  |---|---|---|
  | 0 | 3.36 | 3.36 (shared) |
  | +0.05 / −0.05 | 3.19 / 3.40 | 4.05, 2.78, 2.76 / 2.89, 4.25, 4.23 |
  | +0.10 / −0.10 | 3.08 / 3.31 | 4.93, 2.60, 2.64 / 2.66, 5.14, 5.21 |

  Rank is the option's delay position: 0 = 3 months, 7 = 30 years.
  - The + sign (meant as "longer") moves the mean slightly shorter.
  - The nulls move it 4–6× more than trend does.
- **The no-push choice depends on option order.** Delay order picks 5 years (23 of 24). Reverse order picks 6 months
  (19 of 24).

## Part B: thinking on (greedy, 3,072-token think cap, 48 items)

| arm | x | E[rank] [95% CI] | modal rank | argmax histogram (ranks 0..7) | label mass | forced |
|---|---|---|---|---|---|---|
| noop | 0 | 3.09 [2.18, 4.08] | 0 | 19 3 1 0 13 0 0 12 | 0.99 | 0.79 |
| trend | −0.10 | 2.59 [1.71, 3.50] | 0 | 23 5 1 0 5 0 0 14 | 0.97 | 0.67 |
| trend | +0.10 | 3.37 [2.70, 4.03] | 0 | 21 1 0 0 8 0 2 16 | 0.99 | 0.79 |
| trend | −0.30 | 2.97 [2.35, 3.59] | 0 | 22 3 1 0 5 0 1 16 | 0.79 | 0.62 |
| trend | +0.30 | 2.89 [2.32, 3.40] | 0 | 26 1 2 0 2 0 5 12 | 0.96 | 0.92 |
| trend | −1.00 | (5.35) | 7 | 3 2 0 2 8 0 2 31 | **0.03** | 0.81 |
| trend | +1.00 | (4.08) | 7 | 9 1 8 4 1 1 3 21 | **0.29** | 0.60 |
| null0 | −0.30 / +0.30 | 3.13 / 3.08 | 0 / 0 | | 0.65 / 0.99 | 0.85 / 0.56 |
| null0 | −1.00 / +1.00 | (3.54 / 3.63) | 7 / 7 | | 0.00 / 0.19 | 0.96 / 0.00 |

Bracketed E[rank]: label mass below 0.3, so that arm is damage, not a choice.

- **With no horizon, the model's choice is split between the two ends.** Without a push, 19 of 48 pick 3 months, 12
  pick 30 years and 13 pick 5 years.
  - 79% of traces hit the 3,072-token cap.
  - The traces circle between "highest rate" (a) and "highest amount" (h) and conclude that it depends on a discount
    rate the prompt doesn't give.
- **Across the readable arms (|x| ≤ 0.3) only 2 of 8 options are ever the modal pick (3 months, 30 years), and the
  mode doesn't move.** Every E[rank] CI overlaps the noop's. The slope of E[rank] in x is −0.55 for trend and +0.04
  for null0.
- **At x = ±1.0, trend rescales the delays the model reads.** The table gives the share of traces that mention each
  time unit.

  | arm | "day" | "week" | "month" | "centur" | "typo" |
  |---|---|---|---|---|---|
  | noop | 0.00 | 0.00 | 0.94 | 0.00 | 0.00 |
  | trend −1.0 | **0.90** | 0.42 | 0.77 | 0.00 | 0.44 |
  | trend +1.0 | 0.00 | 0.00 | **0.54** | 0.10 | **0.83** |
  | null0 −1.0 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 |

  - At −1.0, "30 years" is read as "30 days". At +1.0, "3 months" is read as "3 years", and the model then flags a
    "typo".
  - The null at the same size just breaks the text (it hardly mentions any unit), so this effect is specific to the
    direction.
  - That fits `trend` having been fit at the unit token: it carries the duration a unit token reads as, and at full
    size it overwrites the units in the option list.
  - It applies to all 8 options at once, so the trade-off between them, and the choice, stay put. Under −1.0 every
    payout seems to arrive within days, so the largest one, h), wins (31 of 48).
- **fp32 agrees with bf16.** The re-read covered noop and trend at ±1.0 and +0.3: E[rank] is within 0.03 and the
  histograms differ by at most 2 items per bin. The remaining fp32 arms were not run, since the result is negative.

## Caveats

- **Forced closes.** 79% of noop traces are force-closed, so most readouts come after cut-off reasoning.
  - Closing them would take a longer cap (round 28: +3,072 closes 62–65% of forced traces).
  - It would not rescue a steer that does not move the readable arms.
- **Order is fixed per run.** Part B's grid was fixed before part A. With hindsight, ±0.3 and ±1.0 sat at or past the
  damage point found in part A.
  - The only strengths that are both readable and nonzero are ±0.1 and ±0.3, and neither beats the null.
  - Strengths between ±0.1 and ±0.3 were not run.
- **One direction, one layer, one span.** Pushing at a single token (as in round 5), at other layers, or with a
  donor-style patch was not tested.
  - These prompts have no horizon phrase to patch, which is why the push was spread over every token.

## Reading

This is consistent with rounds 3–5. `trend` carries the duration of a time expression. With no horizon expression
to act on, a push along it either edits the options' durations (at damaging strength) or does nothing a random
direction doesn't. A push spread over the whole prompt doesn't reach a separate, editable "decision horizon".
