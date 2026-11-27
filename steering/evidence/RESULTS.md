# Evidence for the completion plan: results

Run 2026-11-27. The rules were written in `PLAN.md` before the data they judge, except where an amendment says
otherwise. Model: Gemma 4 31B (`google/gemma-4-31B-it`, revision `842da379`). Bank: `prompt_bank/data/t0_s0`, the
200 verification prompts. Every number below is printed by a committed script: `exp1_directions.py`,
`exp2_noise_floor.py` (CPU, on saved files) and `analyze_gpu.py` (reads `results/gpu_nothink`, `results/gpu_think_L*`);
its full output is `results/analysis_all.txt`.

Terms. *l* = log10(stated horizon / far option's delay); the far option fits the horizon when l > 0. *High-return
prompts*: the 130 of 200 whose far option implies an annual return of 10% or more (the model picks far on these
whenever the horizon allows it). *Readout*: with thinking off, the difference of the two answer-label logits after
the fixed opening of the reply, one forward pass, no generation. *Donor patch*: take a second prompt, identical
except for the horizon number (written in the same number of tokens), and copy its activations at the horizon
tokens, at one layer, into the first prompt. *Mirror donor*: horizon moved from l to −l (to the other side of the
boundary). *Same-side donor*: |l| changed by 0.2, same side. *Switch point*: the l at which the fitted share of far
choices crosses halfway between its lower and upper plateau.

## Verdicts

| # | Question | Rule (supports if) | Result | Verdict |
|---|---|---|---|---|
| 1 | Can a horizon direction be fitted that is not the choice direction? (thinking off, saved activations) | some site/layer reads held-out horizons within regimes at ≥ 0.5 and has \|cosine with choice\| ≤ 0.5 | 99 of 192 candidates (layers 10 to 40); best: last horizon token, layer 20, confound-adjusted probe: +0.99, cosine +0.44; prompt end, layer 28: +0.95, cosine +0.16 | supports |
| 2 | Is the unsteered switch point measured tightly enough to see a shift? | 95% half-width ≤ 0.10 on the high-return prompts | switch −0.020, interval [−0.130, +0.015], half-width 0.073 | supports |
| 3 | Does editing activations at the horizon tokens change the choice the way changing the text does? (thinking off, readout) | mirror patch follows the donor on ≥ 80% of prompts whose donor prompt reads the other way; same-side patch flips ≤ 10% | 100% at every layer 1 to 27 (report half, n = 38), 94.7% at 28, 68.4% at 30, 15.8% at 32, 0% from 40. Same-side patch flips 14.5%, exactly what the same-side donor *prompt* itself does (14.5%) | main clause met, control clause missed |
| 4 | Does the cheap readout agree with real generation under these edits? (amended before data) | share following the donor differs ≤ 10 points | generated choice = readout sign on 98 to 100% of prompts in every arm; following the donor, generation / readout: layer 1 100 / 100%, 13 98.8 / 98.8%, 26 97.6 / 97.6%, 28 92.9 / 94.0%, 30 66.7 / 66.7% | supports |
| 5 | Can the analysis tell a horizon shift from a general push toward one option? (amended before data) | a ±0.2 horizon patch moves the switch point and leaves deep-side shares within 10 points; a choice-direction push changes them by more than 10 | patch: switch −0.025 → −0.200 and +0.090, deep-side shares change ≤ 6.8 points. Choice direction, layers 32 and 38: deep-side far share 77.3% → 13.6% (63.6 points) | supports, with a caveat (below) |
| 6 | Does the edit survive the model's reasoning? (thinking on, sampled generation, 24 prompts) | choice follows the donor on ≥ 18 of 24 and the reasoning states the donor's horizon on ≥ 18 of 24 | layer 1: 24 and 24; layer 13: 24 and 24; layer 26: 23 (one reply ran to the 4096-token cap, unanswered) and 24. The recipient's own horizon number appears in 0 of 72 patched replies. Unsteered: 24 of 24 follow their own horizon | supports |
| 7 | Pilot, no rule: do the fitted directions of experiment 1 shift the horizon when added at the horizon tokens? | — | they move the far share far beyond 19 random directions (e.g. layer 26, 87.7% against 1.5% at ±0.2; largest random difference 14.6 points) but change the plateau shares by 50 to 77 points: a general push at the sizes tried, not a clean shift | open |

## What this establishes

1. **Where an edit works.** With thinking off, replacing the activations at the horizon tokens at any layer from 1
   to 28 has the same effect on the answer as rewriting the horizon in the text; the effect fades over layers 29 to
   33 and is zero from layer 38. The midterm plan steered at layer 38. Share of the text change's effect on the
   readout that the patch reproduces: 1.00 through layer 16, 0.99 at 20, 0.98 at 24, 0.95 at 28, 0.70 at 30, 0.11
   at 32, 0.00 from 38.
2. **Which tokens.** Up to layer 16 the number tokens carry it (number tokens alone 100%, unit token alone 0 to 3%).
   At layers 20 to 28 the last token (" years") alone carries about two thirds (66 to 68%).
3. **It survives reasoning.** With thinking on, a patch at layer 13 or 26 makes the model reason about the donor's
   horizon: it writes the donor's number when it restates the constraint, in several replies "re-reads the prompt"
   and quotes the donor's number, and chooses accordingly. Replies that re-read or say "Wait": unsteered 4 of 24,
   donor prompt 13, mirror patch 12 (layer 1), 5 (layer 13), 13 (layer 26); the patch does not confuse the model
   more than the text change does. The same-side patch also replaces the number in the reasoning (24 of 24) and
   leaves the choice alone (24 of 24).
4. **The cheap readout is valid with thinking off**, including under edits.
5. **A fitted direction that reads the horizon and is not the choice direction exists** at prompt positions.

## Caveats

- **Experiment 3's control clause was missed** (14.5% against ≤ 10%). The patch flips exactly as often as the
  same-side text change, so this is the model's softness near the boundary with thinking off, not an artefact of
  patching. The rule as written is still not met.
- **Amendment 2 was made after seeing experiment 3.** The pre-set selection rule returned layer 1, which is close
  to rewriting the text. Layers 13 and 26 were added then. Layer 1 is reported, but layers 13 and 26 carry the claim.
- **Experiment 5's caveat.** A choice-direction push at +0.4 also moves the fitted switch point (by −0.16). The
  switch point alone does not separate the two kinds of effect; the plateau and deep-side shares do. The final
  analysis must report both.
- **The patch is not yet a steering method.** It copies activations from a second prompt. The pilot shows that one
  fixed vector does not reproduce it: the mean difference between +0.2 and −0.2 donors has norm 1.0 / 5.4 / 9.5 at
  layers 13 / 20 / 26 against typical activation norms of 321 / 405 / 342, and adding it does nothing at nominal
  size. Whether a direction or curve can shift the horizon cleanly at finer strengths is the open question of the plan.
- **Experiment 6 is 24 prompts, one random seed.** The 12 prompts above the boundary have l from +0.01 to +0.09
  (their mirror donors −0.01 to −0.09); the 12 below have l from −0.45 to −0.37.
- **Thinking-off softness.** Only 84 of 128 high-return prompts have a mirror donor prompt that itself reads the
  other way; the "follows the donor" shares are over those.
- **Near-ties are not reproducible bit for bit.** Two processes on the same machine picked layers 1 and 2 under the
  selection rule because one near-tie readout changed sign. The analysis uses the first process's selection.
- One model, one bank, the first template family only.

## Cost

One A100 SXM4 80 GB on vast.ai (contract 62854177), about 12:23 to 15:31 UTC; account credit 23.81 → 18.83, so
$4.98. Instance destroyed and confirmed gone.
