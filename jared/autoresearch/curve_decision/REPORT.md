# Does Qwen3-8B decide with the steering curve? Thinking off (2026-12-01)

Spec: `SPEC.md` (pre-approved by Jared 2026-11-30; amendments in its §7). Code: `bank.py`, `bank_prose.py`,
`bank_instruct.py`, `engine.py`, `run.py` (phases A–J), `curves.py`, `rank_heads.py`, `analyze.py`, `figures.py`; tests in `tests/`
(11 pass). Results: `~/SPAR/results/cd/cd/` (`analysis.json` holds every number below). Figures: `figures/`.

**Setup.** Qwen3-8B, bf16, thinking-off render, then `I choose:`; y = logit(far label) − logit(near label) at
the next token (label mass 1.00 on the toy prompts, 0.80 on prose). Layer L = `hidden_states[L]` (edits are
pre-hooks on decoder layer L). "The curve" = the steering bundle `curve-displace … nonone_k4 …
L{08,16,24}_horizon_last`, frozen. Toy prompts: T0 template, 96 bases spread over the six far delays (2–50
years), each with a 16-value horizon sweep and a same-token-count pair (H_lo between the two delays, H_hi ≈ 0.7
decades past the far delay). "Share of the text effect" = edit effect / effect of rewriting the horizon in the
text, both odd ((lo→hi − hi→lo)/2), over 95 pairs (text effect +10.1 logits [9.0, 11.2]). Random nulls are
covariance-matched 4-dim bases (or curves fitted the bundle's way inside them); p = (1 + #null ≥ observed)/(1 + n).

**Baselines: what rewriting the horizon in the text does to the choice.** This is the 100% every share is measured
against. Shares are fractions of the logit shift, not of the change in choice rate (e.g. 0.62 of the toy effect is
about 6.3 of its 10.1 logits).

| Prompts | Horizon in the text | Far chosen | Mean P(far) | Mean y |
|---|---|---|---|---|
| Toy, pair low (96) | between the two delays | 20% | 0.21 | −6.1 |
| Toy, pair high (96) | ≈ 0.7 decades past the far delay | 75% | 0.74 | +3.9 |
| Toy, no horizon (29) | none stated | 72% | | +4.2 |
| Toy, base prompts (38) | shorter than the near delay | 34% | | −3.0 |
| Toy, base prompts (32) | between the two delays | 25% | | −5.9 |
| Toy, base prompts (26) | at or past the far delay | 77% | | +4.8 |
| Prose, base (48) | "1 year" / "2 years" | 4% | 0.05 | −16.2 |
| Prose, high (48) | "5 decades" | 35% | 0.35 | −6.6 |
| Prose, sweep at 50 years (48) | "50 years" | 42% | 0.42 | −4.7 |

So the text change moves the toy choice by about +55 points and the prose choice by about +31: prose starts much
further on the near side, so a similar logit push (+10.1 vs +9.6) flips fewer choices. Sources: `A_rows.jsonl`
(toy), `H.jsonl` and `I.jsonl` (prose), with P(far) = sigmoid(y).

## Summary

1. **Thinking off, the model compares the horizon with the far delay.** Rewriting the horizon, the choice flips
   from near to far where the horizon passes the far delay: per-base step at the far delay −0.15 decades (median),
   slope of the step on the far delay 0.65 (`figures/switch.png`, left). Sweeping the far delay instead (54 bases whose
   horizon is longer than the near delay) flips it near where the far delay passes the horizon (median +0.09
   decades), though the flip tracks the horizon with slope only 0.36. On top of the comparison
   there is a **string-match shortcut**: when the horizon string equals the far delay's ("…horizon: 10 years" with
   "… in 10 years") y is +7.9, against +1.6 one grid step longer, in 94% of 80 bases.
2. **The curve holds a large part of what the decision uses, at L8 and L16, but not all of it.**
   - Moving only the horizon unit token's 4 curve coordinates along the curve (no source prompt) moves the choice
     like the text does and flips it near the far delay (L16: step − far delay +0.02 decades; L8 −0.19, slope
     0.67, the same as text's 0.65). Swing over the curve: 11.0 logits at L8, 5.9 at L16, 0 at L24.
   - Source-free share of the text effect (y at the two pair horizons' curve points, read off each base's sweep):
     **0.62 at L8, 0.42 at L16**; 20 random curves 0.12 / 0.16 median, 0.27 / 0.32 max (p 0.048, the floor).
   - It is not the best 4 dims. Writing the other prompt's whole unit-token state carries 0.97 (L8) / 0.63 (L16);
     its top-4 delta directions (dpc4) 0.95 / 0.58, their complement 0.03 / 0.05. The curve's own 4 coordinates
     from the other prompt carry only 0.10 / 0.22 (random 4-dim max 0.04 / 0.18), and everything *but* the curve's
     4 dims 0.88 / 0.33. The gap between 0.10 and 0.62 at L8: real prompts' unit tokens move along the curve's
     coordinates less than the curve's per-horizon means do (pair distance 10 vs 23 units at L8).
   - A PCA curve with k = 16 does better (0.81 at L8, 0.47 at L16), k = 8 0.56 / 0.39. A curve fitted inside
     dpc4 does not (0.08 / 0.21, not above random): dpc4 is mostly *which unit word*, not a smooth time axis.
3. **Several curves, one code? Partly.** The delay curve (near and far delay tokens pooled) and the horizon curve
   share one direction at 46–51° (cos 0.63–0.69); the other three are 71–89° apart. End-to-end chords: cos 0.38
   (L8), 0.48 (L16). Causally, moving the far delay along its own curve at L8 swings y by −14.8 logits (longer →
   near, as it should), but its flip does not track the horizon, and on a 2-D grid (horizon on its curve × far delay
   on its curve) y is closer to additive (R² 0.58 at L8) than to a function of the difference (0.48; cell means
   0.63). So the two durations are read on related but different codes and combined roughly additively at these
   layers; the comparison is made later.
4. **The comparison is made by mid-layer heads that move the horizon from its unit token to the answer.**
   - The unit token alone carries the whole horizon effect up to L8 (whole-state patch 1.00 → 0.97), then less
     (L16 0.63, L20 0.27, L22 0.12, L24 0.00). Single-position patches: at L24–28 it sits at the last two tokens
     (`:` 0.53–0.66, ` choose` 0.28–0.29).
   - Head-output patches (32 pairs, every head, horizon to answer): no single head carries more than 0.38. Ranked
     on those pairs and tested on the other 63: **top 5 heads 0.84, top 10 0.95, top 20 0.99; all 256 heads of
     L18–25 1.00**, L0–17 0.67, L26–35 0.46. The 13 heads picked by attention alone (≥ 5% from the answer to the
     horizon's unit token) carry 0.52. Mid-layer heads reading the horizon and the delays: L18H11 (far 7%), L18H28
     (horizon and far), L19H31 (horizon, near, far), L20H3 (horizon 9%), L23H26 (horizon 8%, far 4%).
5. **Without a stated horizon (personas, time scale implied, options fixed at 6 months vs 3 years).**
   - The choice follows the implied scale: ρ 0.61 (user personas 0.57, system roles 0.65). Sweeping the far delay
     in text, the flip point moves with the scale (ρ 0.59). So an implicit horizon enters the comparison.
   - The far delay's token carries part of it: writing the "3 years" state from the persona with the most
     different scale into another carries **0.37 of the whole-prompt persona effect at L16** (0.10 at L8, 0 at
     L24); its horizon-curve coordinates 0.15 (random median 0.09, p 0.09 with 10 nulls). Context changes how
     "3 years" is encoded, and that change is causal. Moving the far delay along the horizon curve at L16 flips the
     persona choice at a point that moves with the scale (ρ 0.52).
6. **Natural prose with the horizon stated in its own words (E21's 24 scaffolds × 2 option pairs).** The choice
   follows the horizon there too (step 0.15 decades before the far delay; base horizon → 50 years: +11.5 logits).
   - **The steering curve transfers poorly.** Moving the horizon's unit token along it carries 0.18 (L8) / 0.20
     (L16) of the text effect: not above 20 random curves (median 0.10 / 0.11, max 0.33 / 0.21; p 0.14 / 0.095).
     The toy-fitted k = 16 curve carries **0.65 at L8** (p 0.048, the floor) but 0.20 at L16.
   - **The toy-found carriers do transfer.** Base horizon ↔ "5 decades" (same token count), 48 pairs, text effect
     +9.6: whole unit-token state 0.92 (L8) / 0.16 (L16); the toy's dpc4 0.84 / 0.22; the toy k16 subspace 0.51 /
     0.12; the curve's 4 coordinates 0.07 / 0.08 (random 4-dim median 0.01, max 0.12 / 0.06). In prose the horizon
     leaves its unit token earlier than in the toy prompt (0.16 at L16 against 0.63).
   - **The toy-ranked heads carry it in prose.** Top 10 heads (ranked on toy pairs) 0.77, top 20 0.91, all of
     L18–25 0.95. In prose the heads that attend to the far delay carry more (0.49) than those attending to the
     horizon (0.18), the reverse of the toy (0.29 / 0.52).

7. **Plainly asking (phase J, added after the main run).** The same prompts with the horizon unchanged and one
   instruction added, either as a line before the FORMAT line ("user") or in the system message ("system"). The
   cleanest comparison starts from the same low-horizon toy prompts (20% far, y −6.1) and pushes toward far three
   ways:

   | Push toward far, from the low-horizon toy prompt | Far chosen | Shift in y (logits) |
   |---|---|---|
   | Rewrite the horizon past the far delay (the text baseline) | 20% → 73% | +10.0 |
   | Move the horizon token along the curve to the high horizon's point, L8, k = 4 bundle (base prompts) | 30% → 59% | +6.2 |
   | Same, k = 16 curve | 25% → 66% | +8.2 |
   | Add "Read both options carefully before you choose." (neutral control) | 17% | −0.4 [−0.7, −0.1] |
   | Add "Think long-term." | 32% | +3.0 [2.6, 3.4] |
   | Add "You are patient: you value outcomes far in the future as much as outcomes soon." | 68% | +9.1 [8.2, 10.0] |
   | Add "Prefer the option that pays off later." | 99% | +20.2 [18.4, 22.1] |

   (User placement; system placement is weaker for all three: +2.1, +6.9, +15.1. The curve rows are read off the
   phase B/F sweeps on the base prompts, so their start is not the same 20%.)
   - **Asking works about as well as the horizon text, or much better, depending on wording.** "Think long-term"
     gets about a third of the text effect, "you are patient" about all of it, and "prefer later" twice it. The
     short-term mirrors push as hard the other way (on the high-horizon prompts "Think short-term" takes far choices
     from 73% to 30%, "you are impatient" to 0%). The neutral line moves y by 0.4–1.7 logits, so the "Think
     long-term" effect on the toy prompts is small but real.
   - **An instruction overrides the stated horizon.** On the low-horizon prompts the far payoff falls outside the
     cutoff the prompt states ("Only outcomes within the next 1 year matter"), yet "you are patient" makes 68% pick
     it and "prefer later" 99%. In prose "you are patient" takes the far option from 4% to 42%. The model weighs
     the stated cutoff as one preference among others, not as a rule.
   - **Without a horizon the instruction decides it outright.** On the no-horizon toy prompts (72% far)
     "Think long-term" gives 93% and "Think short-term" 3%: the long/short swing is 20 logits there against 12 on
     the low-horizon prompts, so a stated horizon damps the instruction but does not stop it.
   - The curve edit at L8 sits between "Think long-term" and "you are patient" in size; it is not a stronger handle
     than a sentence of prompt. Its value is as a measurement, not as a lever.

## Reading

- The model decides by comparing two durations. With thinking off, the comparison runs through 5–20 attention
  heads in L18–25 that read the horizon (and the delays) and write to the last two tokens. The same heads, ranked on
  the toy prompt, carry the effect in natural prose.
- **The steering curve is a real but partial, template-bound handle.** On the toy prompt, moving along it alone
  gets 42–62% of a real horizon change and flips the choice in the right place; it beats random curves. But the
  dimensions that carry the horizon are mostly elsewhere (dpc4 and the rest of the unit-token state), the curve's
  own coordinates of real prompts carry 10–22%, and in prose the k = 4 curve is no better than random. A k = 16
  curve, fitted the same way on the same toy prompts, is the better handle: 0.81 / 0.65 at L8 (toy / prose).
- **Without a stated horizon** there is no horizon token to steer, but the implied horizon still enters the same
  comparison, partly by changing how the option's own duration ("3 years") is encoded: 37% of the persona effect at
  L16 sits in that one token's state.
- **For alignment and monitoring.** (i) A shortcut: a string match between the horizon and an option's delay adds
  about 6 logits toward that option beyond what the comparison gives. (ii) The decision-relevant time variable
  sits in one token up to L8 (≥ 90% of the effect in both prompt types) and is then routed by a small head set: a
  narrow, testable place to monitor or edit a model's planning horizon. (iii) Implicit horizons are not readable
  as a time scale at the prompt end (previous report) but act through how the durations themselves are encoded,
  so a monitor reading the prompt end would miss them. (iv) A stated time cutoff is not treated as a constraint: one
  added sentence ("you are patient…") makes the model choose the option the cutoff excludes 68% of the time (§7).

## Predictions (SPEC §5) against results

(1) right (switches near the far delay), plus the string-match spike nobody predicted. (2) partly wrong: the curve
snap recovers more than predicted (0.62 at L8, 0.42 at L16 measured erasure-free), the switch tracks the far delay
at L8 with the text's slope; complement > 0 as predicted. (3) right on both counts (shared first direction, rest
apart; additive more than difference); "moving the far delay along the horizon curve moves y the opposite way":
right at L8 (−9.0 over the curve), weak at L16 (−4.2). (4) right in spirit (mid-layer heads), but it takes 5–10
heads, not "a few" single ones. (5) wrong: personas follow the implied scale more (ρ 0.61, not ~0.3), and the switch
point does move (ρ 0.59).

## Checks and caveats

- **Snap erasure.** A snap sets the state's curve coordinates, which also erases its own horizon there; that alone
  pulls both pair members toward the middle and looks like an effect in the pair snaps (the dpc4-curve snap read
  0.56 at L8 while its sweep is flat). Every curve share in the summary is therefore read off the sweep
  (both ends snapped), not from pair snaps. The pair-snap numbers are in `analysis.json` (`patches`, `phase_f`) and
  should not be quoted.
- **Batch shape in bf16.** Head patches ran in batches of 64 against an unpatched run at batch size 1; that shifted
  every patched y by +0.087 logits (0.9% of the text effect), and summed over 1152 heads it looked like −9× the
  effect. Fixed by taking the median over heads as the baseline (phase D) and an unpatched row in the same batch
  (phases G, I). Phase C's arms against phase A's baseline carry the same kind of shift; its noise arm (a 1e-3
  random push) reads −0.003 of the text effect.
- The head ranking (D) and the test (G) use different pairs; the attention-defined group needs no ranking.
- k* choices, bandwidth and the curve recipe are the bundle's; random curves use the same recipe in random bases.
- Persona cross-patch nulls are only 10 (p floor 0.09). Personas' implied scales are E21's pre-registered intervals.
- bf16 throughout; effects are 2–30 logits against a 0.03-logit noise floor (noise arm), so precision is not the
  limit here.
- Thinking off only, Qwen3-8B only.

## Run log and spend

- Box `cd` (vast 63445109, A100 SXM4 40 GB, $0.694/hr), rented 04:59 UTC, destroyed 06:46 after `down` synced the
  results: ≈ 1.8 h, ≈ $1.3. First launch failed at once (no `transformers` in `/venv/main`; installed it; log
  `log_crash1.txt`). Phases A 1 min, B 4 min, C 6 min, D 29 min, E 26 min, F 8 min, G 2 min, H 9 min.
- Box `cd2` (vast 63456595, same type and rate) for phase I, 06:43–07:00 UTC, destroyed after `down`: ≈ $0.2.
- Box `cdj` (vast 63633452, A100 SXM4 40 GB, $0.523/hr) for phase J, 2026-12-02 05:16–05:34 UTC (self-stopped after
  its 10-min grace; results copied off the stopped disk, then destroyed): ≈ $0.2. Phase J ran in batches of 32, so
  its unedited rows differ slightly from phase A's (high-horizon toy: 73% far, y +3.81, against 75%, +3.86); all
  phase J comparisons are within phase J.
- Total ≈ $1.6 of the $5–6 cap (first three bullets ≈ $1.4 on 2026-12-01) (`just burn` $70.05 → $73.32, of which $1.92 is box `t4`, another session's).
  `just status` afterwards: only `t4` up.
- Killing the old job wrappers before phase H also killed that `just ssh` session (its own command line matched
  the `ps | grep`); no harm, relaunched in a separate call. Memory note updated.
