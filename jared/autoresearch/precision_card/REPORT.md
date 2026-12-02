# Precision card: a source-free horizon edit vs prompting, thinking on. Qwen3-8B (box prec, run 2026-12-02 UTC)

Spec (pre-registered, unchanged): `SPEC.md`. Driver: `../box_precision.sh` under `../box_genpatch_job.sh`. Results: `~/SPAR/results/prec/precision/` (`choose.json`, `main/gencheck/`, `delta_basis_L{8,16}.npz`, `map_states_L{8,16}.npz`, `log.txt`, `analysis.json`). Tables: `analyze.py`.

**Setup.**
- Qwen3-8B, thinking on, greedy regenerated reasoning, force-closed at the cap, fp32 scoring (TF32).
- **Main items: T0 verification offset 1** (24 pairs × 2 option orders = 48 items), never used for any choice.
- Spillover items: 12 offset-2 pairs with the horizon moved far from the far delay (`build_bank.py`).
- All 72 items run in one batch per arm, with one regenerated noop shared by every arm: P(far) 0.29, 19% force-closed, the reasoning adopts the stated horizon in 90% of traces.

**Definitions.**
- y = logit(far) − logit(near).
- Odd y = (y₊ − y₋)/2, with a 95% pair bootstrap.
- "Natural" = the +, − and noop traces all closed on their own.
- dy = paired shift against the noop on natural items.

**The edit (`sf`).**
- Where: the horizon's unit token only, in the prefill.
- What: the 4 delta-direction coordinates (dpc4, fit prompts only) move from where a map puts the stated horizon to where it puts the target, c(target) − c(stated). Every other direction is kept.
- The map: c(horizon) = a_unit + b_unit·log10(number), fitted on the 151 fit prompts' own states at −2..+2 unit rungs. No donor prompt, and no verification prompt or horizon in any fit.
- Target: the stated horizon one unit rung away (years → decades / months), the same target the donor patch's source states.

**Trace horizon.**
- The *adopted* horizon is the duration mentioned most often next to "horizon / time frame / period" in the reasoning, with the options' delays excluded.
- Error = |log10(adopted / target)| in decades.
- On round-3 traces the parser read the L8 donor at the target in 43/48 traces (error 0.02) and the noop at the stated horizon in 43/48.

## Summary

- **Stage C (thinking off, offset 0) chose L8, mode shift.** Odd effect of each condition:

  | layer | text rewrite | donor full | donor dpc4 | sf set | sf shift |
  |---|---|---|---|---|---|
  | L8 | +7.10 | +7.03 | +3.79 | +4.05 | **+4.14** |
  | L16 | +7.10 | +4.75 | +2.62 | +2.85 | +2.88 |

  Set and shift are a tie. At both layers the source-free edit matches or exceeds the donor's own dpc4 coordinates.

- **Main results, held-out offset 1 (L8):**

  | arm | odd y, all | natural (n) | P(far) +/− | forced +/− | names target +/− | adopts target +/− | error, decades +/− | dy natural + / − |
  |---|---|---|---|---|---|---|---|---|
  | noop | | | 0.29 | 0.19 | | (stated 0.90) | 1.0 | |
  | **sf ±1** | **+4.44 [+2.99, +5.87]** | +4.87 [+3.11, +6.80] (30) | 0.58 / 0.15 | 0.23 / 0.12 | 0.88 / 0.50 | 0.77 / 0.46 | **0.12 / 0.55** | +8.26 [+4.56, +12.11] / −2.06 [−4.82, +0.76] |
  | donor `full@horizon` ±1 | +6.61 [+5.16, +7.98] | +7.03 (22) | 0.60 / 0.04 | 0.21 / 0.21 | 0.85 / 0.90 | 0.81 / 0.83 | 0.05 / 0.03 | +9.35 / −5.28 [−8.02, −2.97] |
  | donor `dpc4@horizon` ±1 | +4.49 [+3.08, +6.05] | +4.86 (30) | 0.58 / 0.15 | 0.27 / 0.08 | 0.85 / 0.46 | 0.71 / 0.46 | 0.19 / 0.55 | +7.71 / −1.34 |
  | `patch:text` ±1 (target written into the CONSTRAINT) | +6.10 [+5.04, +7.21] | +5.55 (24) | 0.58 / 0.00 | 0.31 / 0.17 | 0.92 / 0.90 | 0.85 / 0.88 | 0.07 / 0.00 | +7.25 / −5.13 |
  | **`prompt:set` ±1** ("Use a time horizon of <target> for this decision.") | **+0.71 [−0.04, +1.46]** | +0.91 (24) | 0.27 / 0.21 | 0.23 / 0.23 | 0.92 / 1.00 | **0.25 / 0.23** | **0.75 / 0.83** | +2.21 [−0.54, +4.87] / +0.89 |
  | `prompt:shift` (E22, 100×) | +1.58 [+0.55, +2.56] | +1.51 (12) | 0.33 / 0.10 | 0.29 / **0.62** | 0.98 / 0.88 | 0.58 / 0.44 | 0.83 / 1.10 | +3.14 / −0.33 |
  | `prompt:neutral` (+ only) | | | 0.29 | 0.25 | | | | +0.70 [−1.84, +3.05] |
  | sf ±2 | +4.31 [+3.26, +5.44] | +4.80 (26) | 0.62 / 0.12 | 0.25 / 0.27 | 0.00 / 0.88 | 0.00 / 0.67 | 1.36 / 0.36 | +8.19 / −0.32 |
  | `prompt:set=2` ±2 | +0.42 [+0.01, +0.84] | +0.45 (29) | 0.31 / 0.25 | 0.23 / 0.19 | 0.81 / 0.96 | 0.12 / 0.12 | 1.75 / 1.50 | +3.65 / +2.18 |
  | 6 sf nulls (same recipe, random 4-dim covariance-matched bases) | −0.69 to +0.65 | | 0.21–0.33 | 0.15–0.35 | 0.00 | 0.00 | 1.0 | |

- **C1, does the source-free edit work? Partial by the pre-registered rule.**
  - It is above all 6 nulls (max +0.65; p = 1/7, the floor) and its CI excludes 0.
  - It makes the reasoning adopt the target: 77% on +, 46% on −. The nulls: 0%.
  - It reaches **0.67 [0.48, 0.89] of the donor patch**, against a 0.70 bar. Paired difference −2.18 [−3.67, −0.67].
  - **It equals the donor's own dpc4 coordinates: ratio 0.99 [0.78, 1.25]**, difference −0.06 [−1.05, +0.90]. The fitted map fully replaces the donor prompt.
  - The shortfall is the 4-dim subspace. At L8, dpc4 carries 68% of the full patch; at L16 in round 3 it carried 86%.
  - As with round 3's dpc4, the − side is the weak one: it adopts the target 46% of the time, its natural dy is −2.06 with a CI over 0, and P(far) is 0.15 against the donor's 0.04.
- **C2, more precise than the set-value sentence? Passes on (a), with a large qualification.**
  - (a) **Adopted-horizon error, sf − set: −0.49 decades [−0.63, −0.35]**, over 87 paired cells.
  - Effect condition: sf odd y +4.44 against set's +0.71, difference +3.72 [+2.26, +5.38]. That is far above half of set's effect.
  - (b) Spillover: no difference, +1.15 [−3.13, +5.66] (see the spillover bullet below).
  - (c) Forcing: no difference, −0.05 [−0.17, +0.06] at ±1.
  - The edit is not significantly worse on any metric.
  - **The qualification: the sentence barely works at all.**
    - It contradicts the CONSTRAINT line ("18.23 years"), and 92–100% of its traces name both values.
    - The reasoning mostly treats the sentence as a typo ("18.23 years, not decades") and keeps the stated horizon (36/48 on +).
    - So "the edit beats a sentence that names the value" is true and large, but it is a win over a contradictory instruction.
  - **Rewriting the stated horizon itself (`patch:text`) beats the edit.** Error, sf − text: +0.30 [+0.17, +0.45]. Odd y, sf / text: 0.73 [0.52, 0.92]. On explicit horizons the most precise "edit" is still the text.
- **C3, dose: not monotone.**
  - ±2 gives +4.31 against ±1's +4.44, difference −0.13 [−1.26, +1.06].
  - The + side saturates. At +2 the target is centuries, but the reasoning adopts decades (27/48) or the stated horizon (15/48), never centuries; error 1.36. The map's "centuries" coordinates read as decades.
  - The − side does reach its −2 target: weeks are adopted 32/48, error 0.36.
  - **Against E22's 100× sentence at about the same dose:**
    - odd y +4.31 against +1.58, difference +2.72 [+1.39, +4.10];
    - forced rate 0.20 lower [−0.32, −0.08]: `shift_short` derails 62% of traces against the noop's 19%, which replicates E22's caveat;
    - adopted error no different, −0.13 [−0.38, +0.12].
- **Spillover set: uninformative, so (b) is untested.**
  - On the 6 "both" spill pairs (h = 24× the far delay), the noop already picks near on 92% of items, so a push toward near has no room.
  - Every arm *raises* y there instead (signed scale: sf −5.0, set −7.0, text −8.0, neutral −1.0). That is the reasoning re-reading the horizon and correcting the noop's error.
  - On the 6 near_only spill pairs, where the noop is right:

    | arm (+) | shift toward far | wrong |
    |---|---|---|
    | sf | +2.95 | 1/12 |
    | set sentence | +2.64 | 0/12 |
    | text rewrite (a real horizon change) | +5.39 | 2/12 |

  - No arm leans more than a real horizon change does, but these 24 items can't separate the edit from the sentence.
- **Target accuracy** (choice = the rational answer at the target):
  - + side, where every main cell crosses: sf 0.58, donor 0.60, text 0.58, set 0.27, shift 0.33.
  - − side, where the cells are aligned: every arm 0.86–1.00.
- **Spend: about $3.8** of the $6 cap.
  - Box prec: vast 63603217, A100 SXM4 80 GB, Czechia, $1.183/hr.
  - Rented 01:08 UTC; job 01:21–04:09; destroyed about 04:17 by `just box=prec down` after syncing.
  - 3.18 h × $1.183 ≈ $3.76, about $3.9 with vast's ~4%.
  - `just status` afterwards: "no boxes up -- $0.00/hr". The on-box self-stop was set at 05:46 UTC (≤ $5.7).

## Reading

- With thinking on, an activation edit with no donor prompt can *set* a horizon. Read the stated horizon, look up where a 4-dim map puts the target, and move the unit token there.
  - On held-out items it equals a donor patch in the same 4 dims, and the reasoning restates the target.
  - It reaches two-thirds of a whole-state donor patch, with no extra derailing.
- Against prompting, the result depends on what the prompt does:
  - An appended instruction that names the target loses badly. The model resolves the conflict with the stated horizon in favour of the statement.
  - The 100× instruction moves the answer but derails the short side.
  - Changing the stated number (the text arm) is as strong as the donor patch and more precise than the edit.
  - So the edit's advantage is specific: it changes what the model *takes the stated horizon to be*, with no contradiction visible in the prompt. It is not more precise than simply stating a different horizon.
- The edit is precise in kind: it installs one target horizon that the reasoning names. It is not precise in dose: it can't reach centuries.

## Caveats

- **C1's 0.70 bar is missed by a little (0.67), and its CI spans the bar.** "Partial" is the pre-registered label; I would not read much into 0.67 against 0.70.
- One layer (L8) and one mode (shift) were chosen on offset 0 with thinking off. Set and shift tied there (4.05 vs 4.14). k = 4 was inherited from round 3, where it was picked at L16.
- All main items are "N years" near the far delay. So ±1 rungs always cross on the toward side and never on the away side. The map's generality to other units on held-out items is untested.
- Spillover items: the noop's near bias (92% wrong on the far-correct half) made half the set uninformative. A usable design needs items the noop gets right in both regimes.
- Greedy, one trace per item and arm. Natural-trace subsets are 22–35 items.
- The noop must be regenerated on the same box. Round 1's offset-1 noop and this one share 1/48 identical traces (81% same choice, y correlation 0.72).
- The adopted-horizon parser is a regex heuristic. 0–15% of traces have no horizon mention and are left out of the error mean.

## Files

- `precision_card/`:
  - `SPEC.md` (pre-registration)
  - `build_bank.py`, `bank/`, `base/`, `pairs_*.txt` (items)
  - `choose.py` (stage C) and `analyze.py` (tables), tested by `test_choose.py` and `test_analyze.py`
- `../box_precision.sh` (driver).
- `evaluation/patching.py`: `HorizonMap`, `SourceFreeEdit`, `horizon_years`, and a `target` method on the edits.
- `evaluation/replay_eval.py`:
  - `rung_states`, `map_states_file`, `SentenceEdit`;
  - arms `sf:<mode>:dpc<k>`, `sf-null:<mode>:k<k>[i]`, `prompt:{set,shift,neutral}`;
  - options `--gen-pair-ids`, `--force-batch`, `--map-states`;
  - a `target` field in each row.
- `evaluation/trace_horizons.py`.
- Tests: `evaluation/test_patching.py` (10 new), `evaluation/test_trace_horizons.py`. The evaluation suite is 238 passed.
