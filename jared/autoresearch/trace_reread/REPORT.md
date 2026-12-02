# trace_reread: with thinking on, the answer reads the reasoning, but not the horizon it restates. Qwen3-8B (box trace, run 2026-12-02 UTC)

Spec (pre-registered, committed before renting): `SPEC.md`. Driver: `../box_trace_reread.sh` under
`box_genpatch_job.sh`. Code: `evaluation/trace_edit.py` (mentions, token-level edits, `score_rows`),
`patching.RandomDeltaEdit`, `build_plan.py` (local, tokenizer only), `score.py` (box), `analyze.py`, `phase0.py`.
Results: `~/SPAR/results/trace/trace_reread/` (`<set>/<condition>.jsonl`, `log.txt`, `analysis.json`; copies of
`analysis.json` and `log.txt` here).

Setup as rounds 2-3: Qwen3-8B, thinking on, T0 verification offset 0 (24 pairs = 48 items), the cached greedy traces
of rounds 1-3, fp32 weights with TF32, y = logit(far) − logit(near) at the label after the trace. Nothing was
generated: every condition teacher-forces a trace under a prompt state. Odd y = order-balanced (y₊ − y₋)/2 with a
95% pair-bootstrap CI (2,000 resamples, the same for every condition of a set, so shares and differences are
paired). "Share of C" = odd(X) / odd(C) on the same resamples. 23% of noop traces were force-closed (11 items);
"natural" = noop and both patched traces closed on their own (19 items in P).

| condition | prompt state | trace |
|---|---|---|
| C | patched (unit token, ±1 rung donor) | the patched run's own trace |
| D | noop | the patched run's trace |
| B | patched | the noop trace ("A5": the direct route) |
| B_text | prompt text says the ±1 rung | the noop trace |
| A | noop | the noop trace with every restatement "N years" (any form) → "N decades" / "N months" |
| A_first / A_last | noop | only the first / last restatement edited |
| SHAM | noop | every restatement's number nudged one in its last digit ("1.79" → "1.80" / "1.78") |
| E | patched | A's edited noop trace |
| C_rev / D_rev | patched / noop | the patched trace with every source-rung restatement put back to the prompt's rung |
| B_null[0-5] | \|h_src − h\| along a random direction at the unit token | the noop trace |

## Summary

- **Gate passed.** Rerunning C reproduces the stored readouts: odd y +4.475 vs round 2's +4.479, median per-item
  |Δy| 0.08 (base 0.08). S1-S4's C reproduce round 3's to 0.004.
- **P: L16 `patch:full@horizon` (all 48 items).**

  | condition | odd y | share of C | dy + | dy − |
  |---|---|---|---|---|
  | C | **+4.47 [+3.28, +5.73]** | 1 | +5.94 | −3.01 |
  | **D** (noop prompt, patched trace) | **+3.32 [+2.28, +4.41]** | **0.74 [0.68, 0.78]** | +5.36 | −1.27 |
  | C_rev (patched trace, restatements put back) | +4.02 [+2.97, +5.13] | 0.90 [0.87, 0.93] | +5.71 | −2.32 |
  | D_rev | +3.15 [+2.15, +4.23] | 0.70 [0.64, 0.74] | +5.20 | −1.09 |
  | **B** (patched prompt, noop trace) | **+0.91 [+0.73, +1.10]** | **0.20 [0.15, 0.27]** | +0.68 | −1.13 |
  | B_text | +1.50 [+1.21, +1.82] | 0.34 [0.25, 0.46] | +1.15 | −1.85 |
  | E (patched prompt, A's trace) | +1.06 [+0.85, +1.28] | 0.24 [0.18, 0.31] | +1.08 | −1.05 |
  | **A** (noop trace, all ~33 restatements edited) | **+0.21 [+0.08, +0.34]** | **0.05 [0.02, 0.08]** | +0.63 | +0.21 |
  | A_first | +0.04 [−0.01, +0.09] | 0.01 | +0.23 | +0.16 |
  | A_last | +0.01 [−0.01, +0.02] | 0.00 | +0.11 | +0.10 |
  | SHAM | +0.02 [−0.02, +0.07] | 0.00 | +0.40 | +0.36 |
  | B_null ×6 | −0.03 to +0.03 | | | |

  Paired: C − D +1.16 [+0.96, +1.37]; C − C_rev +0.46 [+0.25, +0.67]; C − B − D (interaction) +0.25 [+0.09, +0.42];
  A − SHAM +0.19 [+0.06, +0.32]; A_last − A_first −0.03 [−0.08, +0.02]. B is above all 6 random-direction nulls
  (rank p 0.14, the floor with K = 6; the nulls' largest |odd y| is 0.03).

  Natural items (n 19), same order: C +3.37 [−0.29, +7.19]; D +2.54 (0.75); C_rev +3.14 (0.93); D_rev +2.54; B
  +0.70 [+0.38, +1.25]; E +0.61; A −0.06 [−0.32, +0.23]; SHAM +0.01. The split is the same; the ratio CIs are wide
  because C's own CI reaches 0. On the 11 noop-forced items, C is +11.3, D +8.8 (0.78), B +1.1 (0.10), A +0.6.

- **Secondary sets (descriptive), all items:**

  | set | C | B (share) | D (share) | C_rev (share) | D_rev (share) | C − B − D |
  |---|---|---|---|---|---|---|
  | S1 L16 dpc4 | +3.87 | +0.50 (0.13) | +3.29 (0.85) | +3.64 (0.94) | +3.12 (0.81) | +0.08 [−0.02, +0.19] |
  | S2 L24 full | +2.08 | **−0.00 (0.00)** | +1.94 (0.93) | +1.71 (0.82) | +1.71 (0.83) | +0.14 [+0.08, +0.21] |
  | S3 L8 full | +5.93 | +1.49 (0.25) | +3.84 (0.65) | +5.02 (0.85) | +3.58 (0.60) | +0.60 [+0.39, +0.77] |
  | S4 city_values L16 full | +7.47 | +1.76 (0.24) | +5.32 (0.71) | +6.56 (0.88) | +4.87 (0.65) | +0.39 [−0.08, +0.86] |

  S4 also ran the edits: A +0.52 [+0.31, +0.73] (0.07), A_first +0.25, A_last +0.05 (A_last − A_first −0.21
  [−0.30, −0.13]). Its 39 natural items give the same shares (D 0.73, B 0.21, A 0.08).
  - **dpc4's − side** (restates the source in only 31% of traces) still moves through its trace: D's dy− is −1.58
    [−3.30, −0.02] against C's −2.35, B's −0.46.
  - **At L24 the unit token has no direct effect at all** (B 0.00 [−0.00, +0.00] on 48 items): the patch acts only
    by changing what gets generated, and the generated trace carries 93% of it.

## Against the pre-registered criteria

- **Gate: pass.**
- **T1, "the answer re-reads the written horizon": fails; the kill criterion is met.** odd(A) is 5% of C [2%, 8%],
  far below 30%. It is above SHAM (+0.19, CI excludes 0), so the restatement's meaning is read, but only weakly.
  The reverse edit agrees: putting the patched trace's ~17 source restatements back to the prompt's rung keeps
  90% of C (C_rev) and 95% of D (D_rev / D).
- **T2, "direct route": fails** (B 20% [15%, 27%] < 50%). The direct route is real (above random kicks of the same
  size; B_text, a real prompt change under a fixed trace, gives 34%) but minor. 25% at L8, 13% for dpc4, 0 at L24.
- **T3, "the whole written trace carries it": pass.** D is 74% [68%, 78%] of C; the routes add up with a small
  positive interaction (+0.25, 6% of C).
- **Which mention:** no difference on T0 (both ≈ 0). On city_values the first restatement moves y more than the last
  (+0.25 vs +0.05), but both are small.

## What this says

- With thinking on, the patch reaches the answer mostly **through the reasoning it causes**, ~75% (65-93% across
  layers and domains). Another ~20% bypasses the text (0% at L24), and the remainder is the interaction.
- **The carrier in the text is not the restated horizon.** Round 2's 100% `names_source` was a marker of a changed
  trace, not the channel. Writing "1.79 decades" 33 times into a trace that otherwise reasons about 1.79 years moves
  the answer by 5%. Writing "1.79 years" back into a trace that otherwise reasons about decades keeps 90-95%. What
  carries it is the rest of the reasoning written from the other horizon: converted figures ("17.9 years"),
  comparisons with the delays, and conclusions. This experiment doesn't separate those.
- This resolves the two anomalies that motivated the run. dpc4's − side moves the answer without restating the
  source because the restatement was never the channel; its trace (D 85%) still carries the effect. At L24 the trace
  restates the source but the answer follows less: there is no direct route there, and its traces mix both rungs
  (Phase 0: both rungs in 75-92%, last restatement the source in 42-54%).
- **For steering:** editing the reasoning's horizon tokens would do little. A prompt-side intervention works to the
  extent that it changes how the reasoning goes: the earlier the layer, the more of it also acts directly (L8 25%,
  L16 20%, L24 0%).
- Phase 0 (CPU, before the run) had flagged the same thing correlationally. Within a patch arm, traces whose last
  restatement is the source moved +5.75 [+4.41, +7.10] more. Phase 1 shows the restatement itself isn't what moves it:
  it co-varies with the rest of the trace.

## Caveats

- **A edits only literal "N unit" restatements.** Derived numbers ("about 21 months"), bare-number arithmetic
  ("1.79 − 0.5") and conclusions stay, so A traces are internally inconsistent, and the model may side with the
  majority content. A therefore tests the restatement tokens, not "the horizon the reasoning believes". C_rev /
  D_rev (the same edit run backwards on the patched trace) agree with A, which makes "the restatement isn't the
  channel" the robust reading. Which part of the rest of the trace carries it is open.
- **Teacher forcing.** Edited and crossed traces are off-policy text; the readout is the answer given that text.
- **Even part.** Any trace edit shifts y toward far by +0.1 to +0.6 at both signs (SHAM +0.40 / +0.36). This cancels
  in odd y but is visible in dy.
- **SHAM is a near-sham on the same mentions**, not an irrelevant number elsewhere in the trace. This was chosen and
  pre-registered because T0 traces have almost no decision-irrelevant numbers. S4 had no SHAM (integer horizons).
- One template per set, greedy decoding, one trace per item and sign, 24 pairs. The natural subset is small (P: 19
  items), and its ratio CIs are wide because C's natural CI reaches 0. Forced traces dominate the all-items odd y
  (C +11.3 on the 11 noop-forced items), but the shares are similar on natural and forced items.
- 6 nulls give a minimum rank p of 0.14. The nulls are isotropic, not covariance-matched; they rule out "any kick
  of that size", not "any in-distribution change of the token".
- A's "-year" → "-decade" adds a token ("-de" "cade"): +1.5 tokens per trace on average. The readout is the last
  position of the edited sequence, so nothing is mislocated.

## Spend

Box trace: A100 SXM4 80 GB (Czechia, instance 63604738, $1.170/hr real). Rented ~01:17 UTC, job 01:32-02:09
(download 2 min; 48 conditions at 0.4-1.1 min each). Synced and destroyed by `just box=trace down` at ~02:12 UTC:
**~0.92 h ≈ $1.08, ~$1.12 with vast's ~4%**, of the $6 cap. `just status` afterwards lists no box `trace`. The
self-stop (GPU deadline 03:35, hard stop 04:30) bounded the worst case at ~$3.7.

## Files

- `SPEC.md` (pre-registration), `REPORT.md`, `phase0.py` + `phase0.json`, `build_plan.py`, `score.py`, `analyze.py`,
  `analysis.json`, `log.txt`; `inputs/` (items, run settings, city bank; the plans `plan_<set>.json.gz` are
  gitignored and rebuilt by `build_plan.py`).
- `../box_trace_reread.sh` (driver).
- `evaluation/trace_edit.py` + `test_trace_edit.py`: mentions with any unit and separator, rung steps, digit nudge,
  token-level splice (tested: decodes to the string edit, keeps untouched ids, handles special and multibyte tokens),
  `score_rows`.
- `evaluation/patching.py`: `RandomDeltaEdit` (tested in `test_patching.py`).
- `evaluation/replay_eval.py`: `names_horizon` now matches "N-decade", "N decade" and "N Decades" (old behaviour on
  phrases unchanged).
- Evaluation suite: 244 passed.

## Open

- What in the patched trace carries D: converted figures, comparisons with the delays, or the stated conclusion?
  Truncating or splicing patched-trace segments into the noop trace would localise it, at the same cost as here
  (~$0.5).
