# Does the model decide with the curve? Qwen3-8B, thinking off (spec, 2026-11-30, pre-approved by Jared)

Follows `../curve_outside_toy/REPORT.md` (the L16 k = 4 horizon curve orders durations everywhere, horizon or not;
no implicit time scale is readable at the prompt end). Budget $5–6 hard cap (Jared, 2026-11-30); planned ≤ $4.

## 1. Questions

1. **Behaviour.** Thinking off, does the answer depend on the horizon, and where: does it switch when the horizon
   crosses the far delay (a comparison), or just drift with the horizon?
2. **Does the curve hold what the decision uses?** Moving the horizon token's state *along the curve only* (4 dims,
   no source prompt): does the answer follow as if the text had changed, and does it switch where the far delay is?
   Against: the full-state patch, the curve-coordinate patch from a real counterfactual, the delta basis (dpc4,
   the thinking-on carrier), the curve's complement, and 20 covariance-matched random 4-dim bases.
3. **Several curves, one code?** Curves fitted at the horizon, near-delay and far-delay tokens: principal angles,
   tangent cosines. Causal: moving the far delay along the *horizon* curve, does the answer switch where t(far)
   crosses the horizon? A 2-D sweep (t_H × t_far): does y depend on t_H − t_far (a comparison of two positions on one
   code) or on each separately?
4. **The comparison circuit.** Which attention heads carry the horizon's effect to the answer (head-output patching
   from the counterfactual prompt, all positions after the horizon), what do they attend to, and does their output
   move with the horizon's curve position?
5. **Without a stated horizon.** Personas (E21 scaffolds, time scale implied): does the choice follow the implied
   scale? Sweeping the far delay (text, and along the curve): does the switch point move with the persona's scale,
   i.e. does an implied horizon enter the same comparison even though it is not readable on the curve?

## 2. Setup

- Qwen3-8B, bf16, thinking-off render (`enable_thinking=False`), then the assistant prefix `I choose:` (letter
  labels; read ` a` vs ` b`) or `I choose: ` → read `1` vs `2` (number labels). y = logit(far label) − logit(near
  label) at the last position; label mass = softmax share of the two.
- Layer L means `hidden_states[L]`: edits are forward pre-hooks on decoder layer L (its input).
- Curve: the frozen `curve-displace … nonone_k4 … L{08,16,24}_horizon_last` bundles; t in log10 days.
- Edits at the horizon's last (unit) token unless stated; "span" = all horizon tokens. A source patch needs
  a counterfactual with the same token count, so text positions align.
- bf16 noise floor: a random edit of 1e-3 × the state norm at the horizon token, per prompt.

## 3. Banks (T0 template, controlled)

- **Bases:** 96 T0 rows with a horizon (not `no_horizon`), stratified by far delay (≥ 8 distinct values) and label style.
- **Horizon sweep (text):** each base × 16 horizons, 1 week … 300 years, CONSTRAINT line only.
- **Far-delay sweep (text):** each base × 12 far delays, 1 month … 100 years (option line only, horizon fixed).
- **Pairs for patching:** per base, horizon pairs (H_lo, H_hi) on opposite sides of the far delay, same token count.
- **Fit prompts** (delay curves, delta basis, random-basis covariance): the 700 T0 rows minus the bases.
- **Personas:** the 96 B3 rows (`../curve_outside_toy/banks.jsonl`), far delay swept over the same 12 values.

## 4. Runs (box, forward passes only)

- A. Behaviour: all sweeps above, no edits; plus extraction at L8/16/24 (horizon, near, far tokens, prompt end) for
  every T0 row (curves for the delays; delta basis; covariance).
- B. Curve sweep: per base, at L8/12/16/20, snap the horizon token's k = 4 coordinates to the curve at 15 values of t
  (1.0–5.4). Same at the far-delay token (horizon curve). 2-D t_H × t_far grid (8 × 8) at L16 on 32 bases.
- C. Pair patches per layer (L8/12/16/20/24): full (unit token / span), curve coords from the source, dpc4, complement
  of the curve, 20 random 4-dim bases, noise; both directions (lo→hi, hi→lo).
- D. Heads: for 24 pairs, patch each head's output (o_proj input slice) from the source at all positions from the
  horizon to the end; then, for the top heads, attention to the horizon/delay tokens and output vs swept t.
- E. Personas: far-delay sweep (text) and far-delay curve sweep at L16.

## 5. Readouts and predictions (written before any number)

- Fraction of the text effect: (y_edit − y_base)/(y_text − y_base), pair-bootstrap CIs; random-basis p = share of 20
  nulls at least as large.
- Switch point t* (logistic fit of y vs t per base); slope of t* on log10(far delay): 1 = compares with the far delay.
- 2-D grid: share of y's variance explained by f(t_H − t_far) vs f(t_H) + g(t_far) (additive) vs the full grid.
- Predictions: (1) behaviour switches near the far delay but more softly than the regime rule; (2) the curve snap
  moves y in the right direction but recovers < 50% of the text effect at L16, more at L8; the switch point tracks
  the far delay with slope < 1; complement > 0; (3) delay and horizon subspaces share PC1 (< 30°) but differ after;
  moving the far delay along the horizon curve moves y the opposite way; y is closer to additive than to a
  difference; (4) a few mid-layer heads at the final positions carry most of the effect; (5) personas: choice
  tracks implied scale weakly (ρ ~ 0.3); the switch point in far delay barely moves.

## 6. Cost and stop rule

One box (≤ $0.6/hr, 40–48 GB), a guard that stops it at 6 h after rental whatever happens (`box_job.sh`). Each
phase in its own tmux job with a timeout; analysis local between phases. Stop renting at $5 spent (`just status`).

## 7. Amendments during the run (2026-12-01)

- Curve sweeps and pair patches at L8/16/24 only: those are the layers with frozen bundles (no L12/L20 bundle). The
  full-patch layer profile covers L2–L34.
- Switch point: a best single step (two-level least squares) instead of the midpoint crossing, which the
  non-monotone text sweeps (a spike where the horizon string equals the far delay's) broke. Decided after seeing
  phase A, before phases B–F were analysed.
- Added after phases A–C (not pre-registered): **E**, 20 random-basis curves (the bundle recipe in covariance-matched
  random 4-dim bases) swept like the bundle; a delay curve (near and far delay tokens pooled) swept at the far token
  and in a 2-D grid with the horizon curve; persona cross-patches of the far-delay token ("3 years" in both) between
  personas of the most different implied scale; single-position full patches from the horizon to the answer at
  L8–L28. **F**, curves fitted inside dpc4, and PCA curves with k = 8 and 16, swept and snapped like the bundle.
