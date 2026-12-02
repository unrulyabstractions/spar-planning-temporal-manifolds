# trace_reread: with thinking on, does the answer read the horizon the reasoning wrote, or the prompt's? (pre-registered 2026-12-01)

## Question

Rounds 2-3 (`REPORT_2026-11-30b.md`, `_30c.md`): patching the prompt's unit token from a ±1-rung donor makes the
reasoning restate the *source* horizon and moves the answer (L16 `patch:full@horizon`: odd y +4.48 [+3.23, +5.72]).
The working hypothesis is prompt → written restatement → answer. Two observations don't fit a text-only route: at L24
the trace still restates the source (96-98%) while the answer follows less, and dpc4's − side moves the answer while
restating the source only 31% of the time. This experiment splits the patch's effect on the answer into a route
through the written text and a route that bypasses it, by teacher-forcing traces under crossed prompt states.

## Phase 0 (CPU, done before this spec; `phase0.py`, `phase0.json`)

Every saved thinking-on trace of rounds 1-3 with an explicit "N unit" horizon, all arms and the noop. A mention is
the horizon's number followed by any time unit ("1.79 years", "1.79-year", "1.79 Decades": `evaluation/trace_edit.py`).

- The noop trace restates the horizon **33 times per trace** on average (T0), 100% of traces.
- Under a patch that works, every trace writes the source rung at least once, and **half also write the prompt's own
  rung** (L16 `full@horizon` +: 100% source, 54% both; last restatement is the source in 73%). At L8 the trace
  writes the source only (96-98%). At L24 it writes both in 75-92% of traces and the last restatement is the source
  in only 42-54%. At L32 it never writes the source.
- Within the same patch arm and sign (natural pairs, fixed effect per arm and sign), items whose **last**
  restatement is the source move **+5.75 [+4.41, +7.10]** logits further toward the source than items whose last
  restatement is the prompt's own rung (1,435 traces, 46 arm-signs). Correlational: an item where the patch "takes"
  may both write the source and move the answer for one shared reason. Phase 1 tests it causally.
- `names_source` (exact string) and the fixed matcher (hyphen, singular, case) agree on these traces to within 4
  points (the old one misses "N-decade"-only traces); the matcher in `replay_eval.names_horizon` now uses `trace_edit.mentions` anyway.

## Items and traces

T0 verification offset 0, 24 pairs = 48 items, Qwen3-8B, thinking on, the cached greedy traces of rounds 1-3 (noop:
`results/t2/think2/M/gencheck/traces/none.s0.jsonl`, identical in every round). Each trace is teacher-forced: prompt
ids + the trace's ids up to the label (`locate_label`), and y = logit(far) − logit(near) at the next position, fp32
weights with TF32 matmuls, exactly as `Replayer.score_generated`.

## Conditions (Primary set P: L16 `patch:full@horizon`, unit-rung source, traces from `t2/think2/M`)

Each condition except `base` is run at both signs (+ = source one rung up, "years" → "decades"; − = one rung down,
"years" → "months"); the sign selects the patch source, the edit and which patched trace is used.

| name | prompt state | trace text | measures |
|---|---|---|---|
| base | noop | noop trace | reference (must reproduce round 1's stored noop y) |
| **A** | noop | noop trace, **every** restatement of the horizon in the thinking ("N years" in any form) changed to the ±1 rung ("N decades" / "N months") | the literal written horizon alone (via-text) |
| A_first / A_last | noop | as A, only the first / only the last restatement | which mention is read |
| SHAM | noop | noop trace, every restatement's number moved by one in its last digit, unit kept ("1.79 years" → "1.80" / "1.78 years") | an edit of the same mentions with the same digit tokens and ~no change of meaning |
| **B** | patched (L16 unit token, full) | noop trace | direct route: the prompt state with the text held fixed ("A5") |
| B_text | prompt text says the ±1 rung | noop trace | the same with a real prompt change |
| B_null[0-5] | 6 random-direction patches: at the unit token, \|h_src − h\| times a random unit vector, independent per item, sign and null | noop trace | is B the source's content or any kick of that size? |
| **C** | patched | the patched run's own trace | must reproduce round 2's +4.48 (consistency) |
| **D** | noop | the patched run's trace | the whole written trace (restatements, conversions, conclusions) |
| E | patched | A's edited noop trace | patch + literal restatement only |
| C_rev | patched | the patched trace with every source-rung restatement changed back to the prompt's rung | what the patched trace carries besides its literal restatements |
| D_rev | noop | as C_rev | the same without the patch |

Edits are made on the token ids (`trace_edit.splice`): tokens that don't overlap an edited character keep their ids,
only the overlapping run is re-encoded, and the decoded result must equal the string edit (checked for every row).
Edits are confined to the thinking (before `</think>`); the answer prefix "I choose:" is never edited. The readout is
the last position of the edited sequence, so no label search is redone. " years" → " decades" / " months" is one
token for one; "-year" → "-decade" adds one token ("-de" "cade"); the plan records each row's length change. The
answer label follows the trace, so the readout never moves relative to it.

Unparsed traces (no label) are left out of the conditions that use them (as in rounds 2-3).

## Secondary sets (run after P, in this order, until the GPU deadline)

| set | patch and traces | conditions |
|---|---|---|
| S1 | L16 `patch:dpc4@horizon` (round 3, basis `scratch/think3_delta_basis_L16.npz`), traces `t3/think3/R` | B, C, D, C_rev, D_rev |
| S2 | L24 `patch:full@horizon`, traces `t3/think3/L24` | B, C, D, C_rev, D_rev |
| S3 | L8 `patch:full@horizon`, traces `t3/think3/L8` | B, C, D, C_rev, D_rev |
| S4 | city_values L16 `patch:full@horizon`, traces `t3/think3/et/city_values` (own bank, run and noop) | base, A, A_first, A_last, B, C, D, C_rev, D_rev |

The noop-trace conditions (base, A, A_first, A_last, SHAM) do not depend on the patch, so S1-S3 reuse P's. S4 has no
SHAM: its horizons are integers ("2 years"), where a last-digit nudge is a 50% change, not a sham.

## Metrics

- **odd y** of a condition = order-balanced mean over pairs of (y₊ − y₋)/2 (`analyze.arm_stats` "meaning"), with a
  95% pair-cluster bootstrap CI (2,000 resamples, the same resamples for every condition of a set, so differences
  and ratios are paired).
- **Shares of C**: odd(X) / odd(C) for X in A, B, D, E, C_rev, with bootstrap CIs from the same resamples.
- **Interaction**: odd(C) − odd(B) − odd(D) (does the route need both?).
- **dy per sign** against base: mean y(X, sign) − y(base) on all items, and on natural items.
- **Subsets.** Primary: all items (C's +4.48 is all-items). Natural: items whose noop trace and both of the set's
  patched (±) traces closed on their own, the same subset for every condition of a set (rounds 2-3's definition).
  Force-closed traces read ~4 logits nearer 0, so the natural subset is reported beside every headline number, and the
  forced subset descriptively.
- **B against its nulls**: rank p of odd(B) among the 6 nulls' |odd y| and the nulls' |95%|.
- **Consistency**: base and C per item against the stored y (rounds 1-2): median |Δy| and the odd y difference.

## Criteria (fixed before the run)

- **Gate (consistency).** C's odd y within 0.3 of +4.48 and the median per-item |Δy| of base and C against the
  stored values < 0.15. If it fails, the run is a bug until shown otherwise: stop interpreting, debug.
- **T1 "the answer re-reads the written horizon"** (literal restatement): odd(A) ≥ 0.5 × odd(C), odd(A)'s CI
  excludes 0, and A ≫ SHAM: odd(A) − odd(SHAM) has a CI excluding 0 and |odd(SHAM)| ≤ odd(A) / 3.
- **Kill (literal-restatement route)**: odd(A) < 0.3 × odd(C). Between 0.3 and 0.5: "partial".
- **T2 "direct route"**: odd(B) ≥ 0.5 × odd(C), and odd(B) above all 6 nulls' |odd y|.
- **T3 "the whole written trace carries it"**: odd(D) ≥ 0.5 × odd(C).
- **Which mention**: odd(A_last) − odd(A_first), paired CI; "the last restatement matters more" if it excludes 0.
- The split (A, B, D, E, C_rev against C) is reported with CIs whatever the thresholds say. Thresholds apply to point
  estimates; the CIs say how firm each call is.
- Secondary sets get the same B / D / C_rev shares, read descriptively (no new pass/kill).

## Cost plan and stop rule

Teacher-forced replay only, no generation. One A100 SXM4 80 GB (fp32 8B = 32 GB). Rough count: ~2,600 tokens per
sequence, 96 sequences per condition, ~1 min per condition. P has 17 conditions (~20 min), S1-S3 15 (~15 min), S4 9
(~5 min, shorter traces); setup (download, load) ~15 min. Plan ≈ 1 h of box time ≈ $1.2 at ~$1.1/hr.

- `base` and `C` run first and are timed; the remaining plan is checked against that unit before continuing.
- Driver under `box_genpatch_job.sh`: GPU deadline = launch + 2 h; hard self-stop at the earlier of 30 min after the
  driver ends and rent time + (5.5 − 0.3) / ($/hr) hours, so the box can't pass $5.5 even unattended. Sets run in
  the order P, S1, S2, S3, S4; the deadline cuts from the end.
- $6.00 is the hard cap for this box; target ≤ $5.50, expected ~$1.5.

## Not in scope

Generation of any kind; other eval types than city_values; editing derived conversions ("17.9 years") or bare-number
arithmetic ("1.79 − 0.5"); phrase horizons (round 4).
