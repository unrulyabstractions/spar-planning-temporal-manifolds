# Thinking on, round 3: how many dims carry the unit-token patch, and does it transfer (draft for approval, 2026-11-30)

Goal (Jared): follow up `REPORT_2026-11-30b.md` with $6 hard cap on one A100. Same setup: Qwen3-8B, thinking on,
greedy regenerated reasoning, force-closed at the cap, fp32 scoring, unit-rung sources, T0 verification offset 0
(24 pairs = 48 items) unless noted. Stages in order; the GPU deadline cuts from the end.

## Why

`patch:full@horizon` (L16, the unit token alone) moves the answer +4.48 (71% of the full patch) with the
reasoning restating the source unit 48/48 and no extra loops. The 4-dim curve alone does nothing, so the carrying
subspace is somewhere else. If a few dims carry it, a fixed steer along them might be the first steer that works
with thinking on. And nothing thinking-on has been tested outside T0.

## Stages

| # | arms | what it answers | min |
|---|---|---|---|
| 0 | setup: download, extract L8/L16/L24 at the horizon, CAA + k4 fits per layer, draws, the delta basis | | 15 |
| R | `patch:dpc<k>@horizon`, k = 2, 4, 8, 16 (Jared) | how many dims of the patch's own change carry its effect | 38 |
| R2 | at k* = the smallest k whose odd y ≥ 70% of `patch:full@horizon` (+3.1): `patch:complement:dpc<k*>@horizon` and 3 covariance-matched random k*-dim bases (`patch-null`). If no k reaches it: complement of dpc16 and 3 random 16-dim bases | is it those dims, or any k* dims; is anything left outside them | 38 |
| S | `meandelta@horizon` at x = ±1: add the average patch change (+: mean of the +1-rung deltas, −: of the −1-rung deltas) at the unit token only, no source prompt | does a fixed vector do what the item-specific patch does | 10 |
| L | `patch:full@horizon` at L8 and L24 | at which layers the unit token alone carries it | 19 |
| X | eval-type transfer, thinking on: city_values, public_health, coding_agent (in that order). Per type: thinking-on baseline, noop, `patch:full@horizon`, `patch:dpc<k*>@horizon` | does the mechanism hold outside T0 (same template, other domains) | 50 per type |
| N | the 6 covariance nulls for `caa@from_horizon_on:64` (from 30b) | is that CAA arm a direction | 55 |

Total ≈ 6.0 h if everything runs. Budget (Jared): $8 hard cap, so with boot and margin the box stops by $7.6
(about 6 h of driver time at ~$1.25/hr); N is still the stage the deadline cuts if the estimates run long.

**The delta basis (dpc).** For each fit-role prompt of the k4 curve's fit (reserved horizons, so no verification
item and no verification horizon), at the layer's unit token: d₊ = h(source one unit rung up) − h(target), d₋ the
same one rung down. dpc<k> = the top k right singular vectors of the stacked [d₊; d₋] (not centred, so the mean
change is in it). Saved with the singular values (how much of the delta each k explains, reported) and the two
mean deltas (used by S). Prompts whose unit has no rung above or below are skipped and counted.

**Transfer details.** The eval-type banks are the 2026-11-29b ones (same SITUATION/TASK/CONSTRAINT template, other
domains, explicit "time horizon: N units"), copied with `split` set to verification. About 40 complete base/swap
pairs per type; 24 used. The baseline is `transfer_eval.py baseline items` with the T0 thinking-on run's settings
(sampled, like T0's). k* comes from R; if R2 didn't pick one, X runs `patch:full@horizon` only.

Readouts as in 30b: odd y (pair-bootstrap CI) on all and natural traces, P(far), forced rate, `names_source`,
paired dy vs the noop per sign, and rank p against nulls where run.

## Code (worktree `qwen8b-steering`; tests for each)

1. `patching.py`: `delta_pc_basis(deltas, k)` (top-k right singular vectors, uncentred).
2. `replay_eval.py`: a delta-basis step that reads the fit uids from the curve bundle, runs `source_states` at
   0 / +1 / −1 rungs on the unit token, and saves `dpc.npz` (basis rows, singular values, mean d₊ and d₋, uids
   used / skipped). Arms: `patch:dpc<k>`, `patch:complement:dpc<k>`, and `meandelta` (an additive edit at the
   patch span whose vector is mean d₊ for +x and mean d₋ for −x). Tests: on a toy replayer the basis spans the
   deltas, `patch:dpc<d>` equals `patch:full`, complement + subspace = full, `meandelta` adds exactly the mean.
3. Driver `box_think_steer3.sh` under `box_genpatch_job.sh`, reusing box th's offset-0 items, calibration and noop
   for the T0 stages (as in round 2).

## Not in scope

Free-form (non-templated) prompts: no such bank exists. It needs writing prompts, locating the horizon in free
text and labelling the far option, so it's its own task. Offset 1 (held-out pair set). Steering through the
reasoning.
