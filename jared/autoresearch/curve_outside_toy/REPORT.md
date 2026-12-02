# Does the steering curve exist outside the toy prompt? Qwen3-8B, thinking off (2026-11-30)

Spec: `SPEC.md` (approved 2026-11-30, B2 amended to reuse E21's scaffolds). Arrays: `~/SPAR/results/curve/curve/`
(`L{08,16,24,32}.npy`, `sites.jsonl`, `analysis.json`). Figures: `figures/`. Box `curve` (A100 40 GB, $0.406/hr,
US): extraction 51 s after a 6 min download, self-stopped, copied off and destroyed; about $0.20.

The curve is the steering bundle `curve-displace … nonone_k4 … L16_horizon_last` (k = 4, fitted on 151 T0
prompts at the horizon's unit token, 10 days to 500 years), frozen. "t-hat" = position of a state's nearest
curve point, in log10 days. Random-basis null = 50 covariance-matched 4-dim bases, each with its own curve fitted
on the same toy rows; p = share of them ordering the class at least as well.

## Summary

- **(a) Yes, durations in ordinary decision text land on the toy curve, in order.** At L16, durations in E21's
  prose with the horizon sentence deleted read Spearman 0.94–0.95 against their true log-duration (median error
  0.54 decades, slope 0.95, 1.4× the toy horizon's distance from the curve). In PCA they trace an arc of the same
  shape as the toy curve, just inside it (`figures/curve_coords_L16.png`).
- **But it is a duration code, not a horizon code.** The same words in the toy prompt's delays order better than
  the horizon itself (0.99 vs 0.94). Ages and "time since" read exactly like durations ahead (0.98; offset at equal
  duration −0.01 decades). Nothing about "horizon" is needed.
- **It is not only the unit word.** Within one unit the number counts: years ρ 0.95 (15 values), months 0.86. Equal
  durations in different units land together: 18 months 3.18 / 1.5 years 3.31, 20 years 4.39 / 2 decades 4.34,
  100 years 4.60 / 1 century 4.54, 10 years 4.29 / 1 decade 4.21 (median pair gap 0.15 decades). t-hat alone
  explains R² 0.89 of log-duration on the templated bank; the unit word alone 0.90, both 0.96.
- **The curve's own 4 dims are only mildly special.** On templated durations it beats every random 4-dim basis
  (p 0.02, random median 0.86); on the prose banks it does not (p 0.12–0.14, random median 0.91). Durations dominate
  the variance at these tokens, so most high-variance 4-dim subspaces order them.
- **Non-temporal magnitudes partly ride the same axis at L16/L24.** Distances, masses and money order along t-hat
  within each kind (ρ 0.90–0.95), but off the curve (2.1× toy distance, subspace share 0.011 vs 0.05–0.15 for
  durations), with a slope of 0.29, and no better than random bases (p 0.20). At L8 and L32 they do not order.
- **(b) No implicit time scale at the prompt end.** The toy prompt end has its own duration curve (held-out
  horizons ρ 0.71 at L16, 0.83 at L24/L32), nearly orthogonal to the steering curve (principal angles 83–90°). With
  no stated horizon, the prompt end does not sit on it: persona prompts (time scale implied by who the user is or
  the system role; same options) read ρ 0.12 at L16 (CI −0.09–0.32), 0.20–0.22 at L24/L32, with median errors of
  2.2–3.4 decades. Single-duration templated prompts: ρ ≈ 0 at L16; 0.52–0.62 at L24 but 7.8× off the curve with
  slope ≈ 0, so ranks inside a negligible spread.
- **Context does move a fixed duration's reading, but not specifically along the curve.** In the persona bank the
  options are identical ("3 years") for every row, yet the far delay's t-hat moves over ~0.8 decades, against the
  persona's scale (ρ −0.76 user personas, −0.85 system roles). Random bases show the same pull (median −0.40
  pooled), so it is a general context shift in high-variance directions.

Predictions from the spec: (a) right on ordering, wrong on "mostly the unit word" (it is the duration) and on the
distance (only 1.3–1.5× the toy's at L16); magnitudes partly ordered as predicted; age/past = prospective as
predicted. (b) weak as predicted.

## L16 (the steering layer)

| class | n | Spearman [95% CI] | median error, decades | slope | distance vs toy | random-basis median / p |
|---|---|---|---|---|---|---|
| toy horizon, fit regimes (gate) | 392 | 0.94 [0.92, 0.95] | 0.26 | 0.95 | 1.00 | 0.83 / 0.02 |
| toy delays (same words) | 1400 | 0.99 [0.99, 0.99] | 0.34 | 0.98 | 0.94 | 0.96 / 0.04 |
| templated, durations ahead | 136 | 0.98 [0.97, 0.98] | 0.46 | 0.65* | 1.27 | 0.86 / 0.02 |
| templated, same duration other unit | 24 | 0.96 [0.87, 0.99] | 0.50 | 0.83 | 1.33 | 0.87 / 0.02 |
| templated, ages / time since | 68 | 0.98 [0.96, 0.99] | 0.47 | 0.62* | 1.43 | 0.80 / 0.02 |
| templated, calendar year (last digit token) | 30 | 0.80 [0.58, 0.92] | 0.43 | 0.40 | 1.83 | 0.62 / 0.08 |
| templated, distances / masses / money | 27 | 0.79 [0.54, 0.92] | – | 0.29 | 2.12 | 0.67 / 0.20 |
| prose (E21, horizon deleted), option delays | 192 | 0.94 [0.92, 0.96] | 0.55 | 0.96 | 1.37 | 0.91 / 0.12 |
| prose, other durations ("lived here 6 years") | 88 | 0.95 [0.92, 0.97] | 0.54 | 0.95 | 1.47 | 0.91 / 0.14 |
| persona: fixed delays vs persona's scale | 192 | −0.39 [−0.51, −0.27] | – | – | 1.64 | −0.40 / 0.47 |

\* The templated grid runs from 30 minutes; the curve stops at 10 days, so everything shorter reads 1.3–1.7.
Inside the curve's range the reading is biased upward by ~0.5–0.9 decades for 1–5 years (2 years → 3.43, true
2.86), as the toy delays are: the curve is calibrated on horizons, and other roles of the same words sit higher.

## Across layers (Spearman; random-basis p in brackets)

| class | L8 | L16 | L24 | L32 |
|---|---|---|---|---|
| toy horizon (fit regimes) | 0.84 (0.04) | 0.94 (0.02) | 0.88 (0.02) | 0.85 (0.02) |
| templated, durations ahead | 0.99 (0.02) | 0.98 (0.02) | 0.98 (0.02) | 0.94 (0.02) |
| prose, all durations (option / other) | 0.93 / 0.99 | 0.94 / 0.95 | 0.91 / 0.93 | 0.78 / 0.66 |
| non-temporal magnitudes | −0.33 | 0.79 | 0.77 | −0.17 |
| within-unit mean (years) | 0.52 (0.98) | 0.41 (0.95) | 0.31 (0.94) | 0.16 (0.92) |
| prompt end: toy (held-out horizons) | 0.27 | 0.71 | 0.83 | 0.82 |
| prompt end: personas (implied scale) | −0.01 | 0.12 | 0.20 | 0.22 |

## Checks

- **Conventions.** Refitting the curve on the bundle's own 151 prompts from these re-extracted states reproduces the
  bundle (principal angles 0.3–1.1°, coordinates within 0.2 against ranges of 24–67). Refitting on all 392
  fit-regime prompts gives the same PC1 (19°) but different PCs 2–4 (66–85°): the curve's minor dimensions depend
  on which prompts it is fitted on. Worth knowing for the k = 4 steering results.
- **Bug caught before reading.** The first analysis pass mixed prompt-end states into the "durations ahead" class
  (ρ 0.66, and a spurious "it is only the unit word"). The planted-curve test now plants those prompt ends off the
  curve and fails on the old code.
- Tests: `tests/` (26 pass: duration labels, token location on the real tokenizer, bank invariants, planted curve).

## Caveats

- Thinking off only; Qwen3-8B only; one fit of the curve (the bundle).
- The prose comes from 24 scaffolds, all two-option money choices; durations there are mostly option delays.
- Calendar years are read at their last digit token, and "years from 2026" is an assumption about the model's now.
- Persona scales are pre-registered intervals (E21), not model reports; personas and system roles differ in
  structure, and the scale may covary with urgency or tone.
- The prompt-end toy curve is partly the decision (regime), which natural prompts without a horizon do not have.
