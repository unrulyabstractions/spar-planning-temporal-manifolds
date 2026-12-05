# E25 results: subspace patching and along-the-curve steering of a stated horizon across 8 options (2026-12-04)

Spec: `Steer8PatchSpec.md`. Script: `autoresearch/scratch/steer8_patch.py` (tests: `tests/test_steer8_patch.py`, 8
pass). Driver: `autoresearch/box_steer8_patch.sh` via `launch_steer8_patch.sh`, under `box_genpatch_job.sh`.
Outputs: `~/SPAR/results/e25b/steer8_patch/` (`report.md`, `summary.png`, one `<part>_<arm>.jsonl` per arm, with part
B's traces). Rebuild with `python steer8_patch.py report --out ~/SPAR/results/e25b/steer8_patch`.

Run: Qwen3-8B, bf16, L16, on two A100 80 GB boxes, about $3.1 in all.
- The first box, e25 (about $1.65), never ran. Its Hugging Face download hung under Xet and then crawled.
- The run itself was on e25b, 19:02–20:13 UTC.

## Answer

**The edits move the choice, but not across all 8 options, because they rewrite the horizon's unit and not its
number.**

- **Thinking on.** Every edit that starts at the unit token changes the unit the reasoning reads:
  - the full patch, the k = 4 subspace patch and the k = 4 curve steer all do it;
  - when the target's unit differs, it happens in 100% of traces, and the number stays the recipient's;
  - "4 months" with a years target is read as "4 years"; "35 years" with a months target is read as "35 months";
  - the answer then follows that hybrid horizon.

  So from one recipient the choice takes two levels, not eight.
- **Thinking off.**
  - Steering along the fitted horizon curve reproduces the unedited behaviour map better than a straight-line steer
    of the same kind, and much better than random directions.
  - But the model only uses about 3 options without thinking, so "all 8" can't happen there.

## Behaviour maps (no edit)

| | E[rank] by interval, 3 m … 30 y | correct option modal | options used |
|---|---|---|---|
| A, thinking off (48 items × 16 horizons) | 1.98, 1.90, 1.78, 2.43, 3.29, 4.07, 5.59, 5.44 | 3 of 8 | mostly 6 m, 5 y, 30 y |
| B, thinking on (16 items × 8 horizons) | 0.33, 1.51, 1.65, 2.79, 3.60, 4.49, 6.11, 6.48 (monotone) | 3 of 8, 5 counting ties | 7 of 8 |

- **Part A's readout is weak.** The 8 labels carry about 0.13 of the softmax at `I choose:`, because the top token is
  ` **` in 723 of 768 items.
- **Part B.** Every trace hits the 2,048-token cap. The model circles on reinvestment, so every answer is read after a
  forced close. Label mass is 0.98.

## Part A: thinking off (24 test items × 8 recipients × 8 donors for patches; 3 recipients × 22 t* for steers)

**Patching.** Error is the mean |E[rank] − the donor's own unedited E[rank]|.

| arm | error | slope / full |
|---|---|---|
| full patch (unit token onward) | 0.12 | 100% |
| subspace k = 2 / 4 / 8 | 0.56 / 0.57 / 0.49 | 83% / 79% / 83% |
| complement of k = 4 | 1.41 | — |
| 5 covariance-drawn random k = 4 subspaces | 0.44–0.95 | 64–89% |
| no edit | 1.92 | — |

- From the unit token onward, the L16 states carry the whole effect on the choice.
- **The subspace result is inconclusive.**
  - The covariance-drawn null subspaces share 16–28% of the fitted horizon subspace (overlap
    ‖Q₄ Nᵀ‖²/4). An isotropic random 4-dim subspace would share 0.1%.
  - So these nulls aren't horizon-free, and they recover nearly as much.
  - A clean test needs isotropic random subspaces, or nulls orthogonal to Q.

**Steering.** Error is the mean |E[rank] − the unedited E[rank] at the target horizon t*|, averaged over t*.

| arm | from 4 months | from 3 years | from 35 years | mean |
|---|---|---|---|---|
| curve, full rank | 0.50 | 0.19 | 0.43 | **0.37** |
| curve, k = 4 | 0.57 | 0.27 | 0.49 | 0.44 |
| linear (per-position slope on log t) | 0.44 | 0.41 | 1.29 | 0.71 |
| random directions, same per-position norm (3) | | | | 1.13–1.43 |
| no edit | 1.24 | 1.14 | 2.27 | 1.55 |

- The curve steers trace the map's S-shape from every start: flat below about 2 years, then rising.
- The linear steer of the same kind overshoots in the middle from 35 years: 5.8 at 10 years, where the map gives
  4.1.
- This is the one result here that favours the nonlinear steer.

## Part B: thinking on (16 test items; recipients 4 months and 35 years × 7 targets)

| arm | from 4 months: E[rank] range | from 35 years | slope / decade |
|---|---|---|---|
| full patch | 0.63 → 4.42 | 2.52 → 6.50 | +2.43 |
| subspace patch, k = 4 | 0.62 → 3.35 | 2.70 → 6.32 | +2.10 |
| curve steer, k = 4 | 0.39 → 3.82 | 2.74 → 6.39 | +2.24 |
| random direction, same norm | 0.92 → 3.57 | about 6 throughout | +0.57 |

**What the reasoning states**, by whether the target's unit differs from the recipient's:

| recipient → target unit | full patch | subspace k = 4 | curve k = 4 | null |
|---|---|---|---|---|
| 4 months → years: reads "4 years" | 100%, E 3.77 | 100%, E 3.11 | 100%, E 3.17 | **100%**, E 3.30 |
| 4 months → months: reads "4 months" | 100%, E 0.75 | 100%, E 0.76 | 100%, E 0.44 | 56%, E 1.81 |
| 35 years → months: reads "35 months" | 100%, E 2.50 | 100%, E 2.70 | 100%, E 2.72 | **0%**, E 5.89 |
| 35 years → years: reads "35 years" | 100%, E 5.75 | 100%, E 6.08 | 100%, E 5.97 | 100%, E 5.97 |

- **A hybrid horizon, then the answer that fits it.**
  - "4 years" should pick 2 years (rank 3), and the edited arms give E 3.1–3.8.
  - "35 months" (about 2.9 years) should also pick rank 3, and they give E 2.5–2.7.
  - Within a unit, the stated number doesn't change, and E[rank] moves only a little (4 months up to 3.8–4.4 across
    year targets).
- **Only one direction of the flip is specific.**
  - A random push of the same norm also turns "4 months" into "4 years" (100%).
  - It never turns "35 years" into "35 months" (0%), while the curve steer and both patches always do.
- **This replicates G3 in an 8-option setting.** The unit token and what follows carry the unit. The written number
  carries the size within a unit. This run never edits the number tokens. They have different token counts across
  horizons, so the span starts at the unit.

## Caveats

- One model, layer, template, prompt split and run.
- Part A's readout has label mass of about 0.1.
- In part B, every answer comes after the cap.
- Part B's steer arm is curve k = 4 by the spec's fallback: no part-A arm kept label mass ≥ 0.5.
- Part A ran the full 8 × 8 patch grid, but part B ran only 2 recipients.

## Next, if wanted

1. **Edit the number as well.**
   - Use horizons whose numbers have the same token count (e.g. all two-digit: 10, 15, 20, 30, 45 months; 12,
     25, 40 years).
   - Then patch or steer from the number's first token. That is the change that could walk the choice through all
     8 options.
2. **Rerun part A's subspace contrast** with isotropic nulls, or nulls orthogonal to Q. It is cheap: forward passes
   only, about 10 min of A100.
3. **Read part A after `I choose: **`** with unspaced labels, to fix its label mass.
