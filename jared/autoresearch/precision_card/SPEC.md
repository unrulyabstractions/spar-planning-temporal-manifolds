# Precision card: a source-free horizon edit against prompting, thinking on (pre-registered 2026-12-01)

Box `prec`, $6.00 hard cap (aim ≤ $5.50). Qwen3-8B, thinking on, greedy regenerated reasoning, force-closed at the
cap, fp32 scoring (`--tf32`). Driver `box_precision.sh` under `box_genpatch_job.sh`. Code: `evaluation/patching.py`
(`HorizonMap`, `SourceFreeEdit`), `evaluation/replay_eval.py` (`rung_states`, `SentenceEdit`, arms `sf:*`,
`sf-null:*`, `prompt:*`, `--gen-pair-ids`, `--force-batch`), `evaluation/trace_horizons.py`, `precision_card/choose.py`,
`precision_card/build_bank.py`.

## Question

Additive steers don't beat a sentence with thinking on, but writing the unit token's state from a donor prompt does
(round 2-3: +4.48 odd y at L16, +5.93 at L8; the trace restates the donor's horizon 100%). Round 3 found the effect in
4 delta directions (dpc4) and that a fixed mean offset there fails, so a working edit must write *item-specific*
coordinates. Two questions:

1. **Source-free.** Can a map from the *target horizon* to dpc4 coordinates, fitted on fit prompts only, replace the
   donor prompt on held-out items?
2. **Precision.** Does that edit set a specific horizon more precisely than a sentence that names the same value:
   lower error in the horizon the reasoning adopts, less spillover onto items whose answer shouldn't change, less
   derailing (forcing), with a monotone dose?

## The source-free edit

At layer L, unit token only, prefill only. Basis U = dpc4 at L (top 4 right singular vectors of the ±1 unit-rung
changes on the CAA bundle's 151 fit prompts; `replay_eval.delta_basis`). Map: on the same 151 fit prompts with their
horizon moved −2..+2 unit rungs (`rung_states`, 5 states per prompt where the rung exists),
c(horizon) = a_u + b_u·log10(number), one line per unit u, least squares with ridge 1 on the slope
(`patching.HorizonMap`). No verification prompt or verification horizon is used. Target = the stated horizon x unit
rungs away (x = ±1: years → decades / months; x = ±2: centuries / weeks), the same target the donor patch's source
states.
- `set`: h ← h + Uᵀ(c(target) − U h). The item's own coordinates are replaced; everything outside U is kept.
- `shift`: h ← h + Uᵀ(c(target) − c(stated)). Keeps the item's own offset from the map (e.g. from decimal numbers,
  which the fit prompts lack).

On the tiny test model, `set` with a map that is exact for one prompt equals the dpc patch in that basis at ±1 and ±2
(`test_source_free_edit_with_an_exact_map_is_the_unit_patch_in_its_basis`).

**Stage C, the cheap choice (offset 0 only, thinking off).** `choose.py` on T0 verification offset 0 (24 pairs, 48
items; disjoint from the main items), "I choose:" prefilled, one forward pass per item and condition, fp32. Per layer
L ∈ {8, 16}: odd effect (y(+1) − y(−1))/2, order-balanced, of text rewrite, donor full, donor dpc4, sf-set, sf-shift.
**Rule: the (layer, mode) with the largest source-free odd effect.** All values are reported. The main run uses that
layer for every edit arm and that mode for sf and its nulls.

## Items (`build_bank.py`)

- **Main: T0 verification offset 1**, 24 pairs × 2 option orders = 48 items (never used for any choice). All "N years",
  N 0.88–55, h/far 0.36–1.85: 16 near_only pairs, 8 both pairs. At ±1 every *toward* cell crosses the far delay
  (near_only at +, both at −) and every *away* cell keeps its answer.
- **Spillover: 12 pairs (24 items) from offset 2** (disjoint from 0 and 1), the horizon rewritten so the toward
  target keeps the rational answer with a 2× margin: 6 near_only pairs at h = far/20 (+1 lands at far/2) and 6 both
  pairs at h = 24·far (−1 lands at 2·far). Same options and phrasings; "1.5 years", "720 years", etc.
- 72 items per arm in one generation batch (fallback 36 on a crash), force-close continuations 24 per pass.

## Arms, in priority order (the GPU deadline cuts from the end)

| # | arm | what |
|---|---|---|
| 1 | noop | regenerated, the reference for every paired number |
| 2 | `sf:<mode>:dpc4@horizon` ±1 | the source-free edit |
| 3 | `patch:full@horizon` ±1 | the donor patch (reference) at the chosen layer |
| 4 | `prompt:set` ±1 | "Use a time horizon of <target> for this decision." appended as the last line (E22 placement), target as the edit's |
| 5 | `prompt:shift` ± | E22's "Act as if the time horizon were 100 times longer / shorter than stated." |
| 6 | `prompt:neutral` (+ only) | "Think carefully about this decision." |
| 7 | `sf:<mode>:dpc4@horizon=2` ±2 | dose |
| 8 | `sf-null:<mode>:k4[0..5]@horizon` ±1 | 6 nulls: the same recipe (map fitted the same way) in covariance-matched random 4-dim bases |
| 9 | `patch:dpc4@horizon` ±1 | donor inside dpc4 (splits map error from subspace loss) |
| 10 | `patch:text` ±1 | the target written into the CONSTRAINT line (what a real horizon change does) |
| 11 | `prompt:set=2` ±2 | set-value sentence at the ±2 target |

## Metrics (main items unless noted; `precision_card/analyze.py`)

- **odd y** = (y₊ − y₋)/2 per item, order-balanced mean, 95% pair bootstrap (24 pairs, 2000 resamples). All traces
  and natural traces (+, −, noop all closed on their own). **Paired dy** per sign vs the noop on natural items.
- **Forced rate** per sign.
- **Trace horizon** (`trace_horizons.read_trace`, reasoning only): horizon mentions are durations within 40 chars
  before / 25 after "horizon", "time frame", "timeframe" or "period", excluding values equal to an option's delay
  (tolerance 0.025 decades). *names target*: any mention equals the target; *adopted* horizon: the most-mentioned
  value (ties → later); **error** = |log10(adopted / target)| in decades (traces with no mention reported as a rate and
  left out of the mean). Checked on round-3 traces before this spec: L8 full@horizon adopts the target 43/48 (error
  0.02), noop adopts the stated horizon 43/48 (error 1.0).
- **Target accuracy**: P(choice = the rational answer at the target horizon) over cells where that answer is defined
  (target ≥ near delay).
- **Spillover (spill items, ±1 arms)**: on each item's toward sign (+ for near_only, − for both), signed shift
  s·(y_arm − y_noop), paired, item bootstrap; and the flip rate to the wrong answer there vs the noop.
- **Dose**: odd y at ±2 vs ±1 (paired difference, CI), and the ±2 adopted error against the ±2 target.
- **Null rank**: p = (1 + #nulls with odd y ≥ sf's)/(1 + 6).
- **Share of donor**: sf odd y / donor odd y, ratio of means with a pair-bootstrap CI.

All "sf vs prompt" comparisons are paired by item (and sign) with a bootstrap over pairs.

## Criteria (fixed now)

- **C1 source-free works**: sf ±1 odd y ≥ 0.70 × donor `patch:full@horizon` odd y (point estimate of the ratio; CI
  reported), its own CI excludes 0, and it is above all 6 nulls. **Kill**: CI includes 0 or ≤ the best null.
  Between (above nulls, < 0.70): "partial".
- **C2 more precise than prompting** (sf ±1 vs `prompt:set` ±1): passes if at least one of
  (a) adopted-horizon error lower, paired CI of (sf − set) < 0;
  (b) spillover lower, paired CI of the toward shift (sf − set) on spill items < 0;
  (c) forced rate lower, paired CI of (sf − set) < 0 over the main ±1 cells;
  **and** sf odd y ≥ 0.5 × set odd y (point). If sf is significantly *worse* than set on another of (a)-(c), the pass
  is reported as qualified. **Null outcome**, reported plainly: set matches or beats sf on all of (a)-(c).
- **C3 dose**: monotone if odd y(±2) > odd y(±1) with the paired CI of the difference > 0; reported against
  `prompt:shift` (100×, about the same dose) descriptively.

## Cost plan and stop rule

A100 80 GB at about $1.0-1.2/hr. Boot + push ~15 min, setup ~15 min, C ~5 min. One arm (both signs, 72 items) is
expected at ~11 min (round 3: ~5 min per sign at 48); arms 1-7 ≈ 75 min, nulls ≈ 66 min, 9-11 ≈ 33 min: ≈ 3.6 h in all,
≈ $4.0 at $1.10/hr. The first arm's time is measured before the rest is trusted. **Stop rule**: hard stop
(`box_genpatch_job.sh`) at rental + $5.70 / (real $/hr × 1.04); GPU deadline 25 min before it; grace 25 min. The
deadline cuts arms from the end of the priority list; finished arms are kept. Teardown with `just box=prec down`
as soon as the job ends.

## Not in scope

Phrase horizons (round 4: the dpc4 code is for written durations), other eval types, other models, sampling.
