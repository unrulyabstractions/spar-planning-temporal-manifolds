# E24 (one-off): steer an unstated horizon across all 8 options

**Status:** approved and run 2026-12-03 (results: `Steer8NoHorizonResults.md`). Exploratory; budget $5 (vast.ai, hard cap).

## Question

With no horizon in the prompt, the model has to pick a horizon itself. Can a push along the L16 `trend` direction
move that horizon far enough that the choice walks across all 8 options, a) (3 months) through h) (30 years)? The
closest precedent is round 5: the same direction moved life-event horizons (+2.25 odd logit) and did nothing on
numbers (`autoresearch/REPORT_2026-12-02.md`).

The items are new, and the pre-registered items in `EvalsPreregPhraseSteer.md` aren't touched.

## Items (48)

- **Options.** Eight delays: 3 m, 6 m, 1, 2, 5, 10, 20 and 30 years. Payouts rise with delay and the annual rate
  falls, from 12% at 3 m to 4.5% at 30 y. Each payout is P·(1+r)^d, rounded to 10 dollars.
  - Under the rule "largest payout that arrives within the horizon", each option is best for one horizon interval.
    That gives 7 boundaries.
  - No rate is stated.
- **Prompt.** The `full_bank.py` choice format: SITUATION, TASK with the options, OBJECTIVE, ACTION and FORMAT. The
  CONSTRAINT line is removed, so no horizon is stated.
- **Scenarios.** 24 of them: 4 situations (household, small business, retirement saver, nonprofit) × 6 principals.
  Each is shown twice, with the options in delay order and in reverse delay order, which cancels position bias.

## Push

- **The push.** Layer 16 residual output: h + x · n̄ · u at every prompt token, in the prefill only.
  - u is `autoresearch/scratch/trend_L16.npz`'s `direction`. + means longer horizon.
  - n̄ is the mean L16 state norm over the items' prompt tokens (about 86).
  - Generated tokens are not pushed, but they attend to the pushed prompt.
- **Null.** Random directions drawn from N(0, Σ), where Σ is the covariance of L16 prompt-token states on these
  items. Each is unit-normalized and given the same x.

## Readout

- **Answer slot.** After `</think>` (natural or forced), the readout teacher-forces `\n\nI choose: `. It reads the
  logits of the 8 label tokens at the next position, under the same push.
  - This is one uniform slot for every trace. It is not the model's own lead, which is a deviation from the project's
    method, accepted here for simplicity.
- **Per item.**
  - p over delay ranks 0–7: the softmax over the 8 label logits, mapped through the option order.
  - E[rank] and the argmax rank.
  - Label mass: the 8 labels' share of the full softmax, a health check.
- **Per strength.** Mean E[rank] with a 95% bootstrap CI over scenarios (both orders kept together), and a histogram
  of argmax ranks.

## Arms

| Part | Thinking | Strengths x | Arms | Item-runs |
|---|---|---|---|---|
| A | off (empty think block) | 0, ±0.05, ±0.1, ±0.2, ±0.3, ±0.5, ±0.75, ±1.0 | trend + 3 nulls | 15 × 4 × 48, forward passes only |
| B | on: greedy, think cap 3072, force-close at the cap | 0, ±0.1, ±0.3, ±1.0 | trend; null 0 at ±0.3 and ±1.0 | 11 × 48 generations |

- Part B's grid is fixed now. It is not chosen from part A.
- If part A shows label mass below 0.5 at |x| = 1.0, part B is still run as planned, and the damage is reported.

## What counts as "across all 8"

- **Primary.** The modal argmax rank over the 48 items, across part B's x grid. It reports how many of the 8 ranks
  are the mode at some x, and whether the mode is monotone in x. The same is reported for part A on its denser grid.
- **Secondary.**
  - Slope of mean E[rank] vs x for trend against the nulls. In part A that is 3 nulls, so rank p ≥ 0.25: descriptive.
  - Per item: the number of distinct argmax ranks visited, and the Spearman correlation of x with the argmax rank.
- **Health.** Label mass, forced rate and think length per arm.

## Implementation

- **Script.** A standalone `jared/autoresearch/scratch/steer8_nohorizon.py` using HF transformers directly. The
  binary near/far readout of `evaluation/replay_eval.py` does not fit 8 options.
  - Stages: `items` (local), `partA` and `partB` (box), `report` (local).
  - It reads its direction file, writes per-arm jsonl, and resumes per arm.
- **Precision.** bf16 for generation and readout. bf16 readout noise is about 0.3 logit, much smaller than the
  multi-logit shifts needed to cross options.
- **Local test.** On the tiny random Qwen3 from `tests/`, run with the mp env: the hook adds only at non-pad prompt
  positions under left padding, the readout indexes the right labels in both option orders, and the stages resume.
- **Tokenizer check** (local, Qwen3-8B tokenizer only): the 8 label ids after `I choose: `.

## Box and budget

- **Box.** One A100 80 GB, NA/Europe, at about $0.74/hr (the price at spec time).
- **Estimated time.** Setup and model download about 20 min, part A about 10 min, part B about 11 × 6 min, so about
  1.7 h in total, or about $1.3.
- **On-box deadline.** The job runs under `box_genpatch_job.sh`. The GPU deadline is up + 3.0 h and the box stops
  itself at up + 3.5 h. The worst case is 3.5 h × the rented $/hr, which has to stay under $4.5, so a box above
  $1.28/hr is not rented. Then `down` after syncing.
- **Overrun order.** If time runs short, the nulls in part B are cut first, then x = ±0.1.
