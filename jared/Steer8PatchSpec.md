# E25 (cheap test): subspace patching and along-the-curve steering of a stated horizon across 8 options

**Status:** approved 2026-12-04 with the thinking-on add-on (part B); budget $5 (vast.ai, hard cap). Exploratory.
Run 2026-12-04 (about $3.1); results in `Steer8PatchResults.md`. Follows E24 (`Steer8NoHorizonResults.md`).

## Question

E24 failed for two reasons. With no horizon in the prompt, the choice didn't depend on one: the model split between
the two ends and argued about a discount rate. And a push on every token rewrote the options' own delays. Here the
prompt states a horizon, and every edit touches only the horizon and the tokens after it, never the option list (the
CONSTRAINT line comes after the options).

1. **Full patch.** Does patching a donor's horizon states walk the 8-way choice to the donor's option? This is the
   ceiling.
2. **Subspace patch.** How much of the full patch does a k-dimensional "horizon subspace" carry, compared with random
   subspaces of the same k?
3. **Nonlinear steering.** Moving the state along the fitted horizon curve μ(t), including to t between the stated
   grid points: does the choice walk through the options in order? Does a straight-line push of the same size do the
   same?

## Items

- **Base.** E24's 24 scenarios × 2 option orders. The options are 3 m … 30 y, payouts rise with delay, and no rate
  is stated.
- **New CONSTRAINT line.** The `full_bank.py` default, placed after OBJECTIVE: "You must select the option that
  provides the greatest benefit for this time horizon: {H}." ACTION says "eight options".
- **16 horizons, 2 per interval.** Under "largest payout within H", each interval has one correct option.

  | interval | horizons |
  |---|---|
  | 3–6 m | 4 months, 5 months |
  | 6 m–1 y | 8 months, 10 months |
  | 1–2 y | 15 months, 20 months |
  | 2–5 y | 3 years, 4 years |
  | 5–10 y | 6 years, 8 years |
  | 10–20 y | 12 years, 15 years |
  | 20–30 y | 22 years, 25 years |
  | > 30 y | 35 years, 40 years |

- **Split by scenario.** 12 scenarios to fit (principals 5k, 10k, 40k), 12 to test (8k, 20k, 75k), both orders in each. Every number reported comes from the
  test split.
- **Explicit numbers only.** No life-event or vague horizons, and no `trend` push (pre-registration,
  `EvalsPreregPhraseSteer.md`).

## Model and readout

- **Model.** Qwen3-8B, thinking off (empty think block), bf16. Forward passes only.
- **Readout.** As in E24 part A. The model is teacher-forced to `I choose:` and the 8 label logits are read.
  - E[rank] and argmax rank (0 = 3 months).
  - Label mass, as a health check.

## Edits (layer 16, prefill)

- **Edited positions P.** From the horizon's unit token (" months" / " years") through the readout token, aligned from
  the end. The text after the horizon is identical for every H, so position j means the same token in every prompt.
  The number tokens are not edited: "4" and "35" differ in token count. Above L16 they keep the recipient's value, so
  the full patch is not an exact donor swap. This matches the earlier `patch:full` (the horizon's last token onward).
- **Curve.** For each position j, μ_j(t) is the mean L16 state over the fit split at each of the 16 horizons
  (t = log10 years, both orders pooled). S_j is the top-k PCs of the 16 means.
  - μ_j(t*) between grid points is linearly interpolated in t, so it is piecewise linear and bends at the grid
    points.
- **Arms.** Recipient r has horizon t_r. The test pairs are listed under "Pass counts" below.

  | arm | edit at each j ∈ P |
  |---|---|
  | full patch | h ← h_donor (same scenario and order, donor horizon t_d) |
  | subspace patch, k = 2, 4, 8 | h ← h + P_S (h_donor − h) |
  | complement, k = 4 | h ← h + (I − P_S)(h_donor − h) |
  | random-subspace nulls, k = 4 (×5) | as subspace patch, with S drawn from the L16 state covariance at j |
  | curve steer, k = 4 | h ← h + P_S (μ_j(t*) − μ_j(t_r)) |
  | curve steer, full rank | h ← h + μ_j(t*) − μ_j(t_r) |
  | linear steer | h ← h + (t* − t_r) β_j, where β_j is the per-position least-squares slope of state on t (fit split) |
  | steer nulls (×3) | the full-rank curve step's norm at each j, along a covariance-drawn random direction |

- **Pass counts.**
  - Patch arms: donors and recipients are the first horizon of each interval, so 8 × 8 pairs × 24 test items =
    1,536 passes per arm.
  - Steer arms: recipients are 4 months, 3 years and 35 years, and t* is a 22-point log grid from 4 months to
    40 years (the fitted range). That is 3 × 22 × 24 = 1,584 passes per arm.

## What gets reported

- **Step 0 (gate): behaviour map.** E[rank] and the argmax histogram for each of the 16 stated horizons, by option
  order, with no edit. If the 8 interval means of E[rank] aren't monotone in H, or fewer than 6 of the 8 intervals have the correct option as
  modal pick, the edit results are reported as uninterpretable.
- **Patch arms.**
  - 8 × 8 recipient × donor tables of E[rank].
  - The slope of E[rank] on donor t, per recipient. Each arm's slope is reported as a fraction of the full patch's
    slope.
  - Whether the subspace patch beats all 5 nulls. That gives rank p ≥ 1/6, so it is descriptive.
- **Steer arms.**
  - E[rank] against t*, with the argmax rank and label mass, for curve k = 4, curve full rank, linear and the nulls.
  - The number of the 8 options that are modal at some t*, and whether the mode is monotone in t*.
- **A positive result looks like this:**
  - the curve k = 4 patch recovers ≥ 50% of the full-patch slope and beats every null;
  - the curve steer walks ≥ 6 options in order with label mass ≥ 0.5;
  - the linear steer of the same size walks fewer.

## Part B: thinking on (added at approval)

- **Items.** 16 test items: 8 scenarios (principals 8k and 75k) × 2 orders. Greedy, 2,048-token think cap,
  force-close at the cap, then read the answer slot as in E24.
- **The edit is prefill-only.** It is applied at the prompt positions of P (the unit token through
  `<|im_start|>assistant\n`), and also when the answer slot is read.
- **Arms in priority order.** Each arm is skipped if the on-box deadline is too near.

  | arm | cases | generations |
  |---|---|---|
  | map | 8 horizons (first of each interval) | 128 |
  | full patch | recipients 4 months and 35 years × the 7 other donors | 224 |
  | best steer | recipients 4 months and 35 years × t* at the other 7 interval horizons | 224 |
  | subspace patch, k = 4 | as full patch | 224 |
  | steer null | as best steer, null 0, norm matched to that arm | 224 |

- **Best steer, chosen from part A by a fixed rule.** Among curve k = 4, curve full rank and linear, pick the largest
  slope of E[rank] on t*, among arms whose mean label mass stays ≥ 0.5 at every t*. If no arm passes, use curve
  k = 4.

## Implementation

- **Script.** A new `autoresearch/scratch/steer8_patch.py`. It reuses `steer8_nohorizon.py`'s items, padding and
  readout. The hook changes from "add a vector" to "replace or add a per-position [|P|, d] block at the masked
  positions".
  - Stages: `items` (local), `run` (box: map, fit, arms, resume per arm), `report` (local).
- **Local tests** use the mp env and the tiny random Qwen3 from `tests/`:
  - the edited positions line up across horizons under left padding;
  - a full patch with donor = recipient leaves the logits unchanged, and so does a curve steer with t* = t_r;
  - a full patch reproduces the donor's own logits;
  - a k = d subspace patch equals the full patch;
  - the readout indexes the right labels in both orders.

## Box and budget

- **Box.** One A100 80 GB, NA/Europe.
- **Estimated time.**
  - Part A: about 26k forward passes, roughly 30 min.
  - Part B: about 1,000 generations in batches of 64, roughly 60–90 min.
  - Setup: about 20 min.
  - Total: about 2.5 h, or about $3 at $1.2/hr.
- **Hard cap: $5.** The job runs under `box_genpatch_job.sh`. The GPU deadline is up + 2.75 h and the box stops
  itself at up + 3.25 h. No box above $1.40/hr is rented, so the worst case is $4.55. Then `down` after syncing.
- **Overrun order.** Arms run in priority order, so whatever is still pending at the deadline is skipped: part A's
  k = 2 and 8 and the last steer nulls, then part B's tail.
