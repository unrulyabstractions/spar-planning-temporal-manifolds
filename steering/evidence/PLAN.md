# Evidence for the completion plan: six experiments, with pass and fail rules fixed before any is run

Written 2026-11-27, before running anything below. The plan being tested is the proposal of 2026-11-26: make
thinking-off Gemma 4 31B the main steering experiment, intervene at prompt positions (the horizon's tokens, the
last prompt token), report methods against a donor-patch ceiling, and confirm the best setting with thinking on.

Everything here runs on the T0 bank `prompt_bank/data/t0_s0` and on the thinking-off baseline run and
activations of 2026-11-26 (`gemma-4-31B-it__t0_s0_nothink`, `gemma-4-31B-it-nothink__t0_s0__horizon`).

## Definitions used by every experiment

- **l = log10(H / D)**: stated horizon over the far option's delay, in decades. The far option pays inside the
  horizon when l > 0.
- **Implied annual return** r* = M^(1/(d_far - d_near)) - 1, with M the reward multiplier and the delays in years.
  **High-return items** have r* >= 10% (130 of the 200 verification prompts). On these the unsteered choice follows
  the horizon: near below l = 0, far above.
- **Readout y** (thinking off): the model input, then the reply's fixed opening ("I choose:" for a)/b) labels,
  "I choose: " for 1)/2) labels, the openings the baseline run wrote), in one forward pass;
  y = logit(far label) - logit(near label) at the next token. y > 0 reads as "far". This is the replay readout,
  and with thinking off it does not depend on any stored reply.
- **Free-plateau switch fit**: P(far) = lo + (hi - lo) * sigmoid(s * (l - loc)), four free parameters, least
  squares. `loc` is the switch point.
- **Selection half / report half**: verification pairs with an odd / even pair number. Any layer or strength chosen
  from results is chosen on the selection half and reported on the report half; full tables are shown as well.

## Experiment 1 (CPU): is there a horizon direction that is not the choice direction?

Fit candidate directions on the extraction split at three sites (the last token of the horizon, the mean of the
horizon's tokens, the last prompt token), every second layer from 2 to 58: CAA (H/D >= 4 minus <= 1/4); the same
contrast inside the `near_only` regime (top third minus bottom third by horizon); a ridge probe for log-horizon; a
ridge probe for log-horizon after regressing regime, both delays and the reward multiplier out of both sides
("adjusted"); and, for reference, the choice direction (chose far minus chose near) and the reward direction.
Whole canonical horizons are held out in five folds; all scores are of held-out projections.

Scores: Spearman correlation of the projection with log-horizon inside each regime; the same among prompts whose
horizon is in years; the cosine with the choice direction; and the AUC of the projection for "chose far" inside the
`both` regime.

- **Supports the plan:** at some layer in 10..40 and some site, a candidate has a mean within-regime Spearman of at
  least 0.5 and an absolute cosine with the choice direction of at most 0.5.
- **Against:** every candidate with within-regime Spearman of at least 0.5 has |cosine with choice| above 0.5.

## Experiment 2 (CPU): can the readout detect a shift?

Bootstrap (2,000 resamples of verification pairs, both option orders together) the unsteered thinking-off switch
point with the free-plateau fit, on all 200 verification prompts and on the 130 high-return ones, from the binary
choices and from sigmoid(y) computed from the stored top logits.

- **Supports the plan:** the 95% interval of the switch point on the high-return items has a half-width of at most
  0.10 decades (one step of the verification grid; a doubling of the horizon is 0.30).
- **Against:** half-width above 0.15 decades.

## Experiment 3 (GPU, thinking off): can the horizon be changed by editing activations at its tokens?

For each verification prompt, donor prompts are the same text with a different horizon number, written with the
same number of tokens (prompts where that is impossible are left out and counted):
`mirror` (l -> -l, the far option's status flips), `same-side` (same sign of l, |l| moved by 0.2: the control),
`shift+` and `shift-` (l -> l +/- 0.2). The donor's residual stream at its horizon tokens, at one layer, replaces
the recipient's at the same tokens (every layer 1..59, one at a time). A self-patch (donor = recipient) must change
nothing.

Measure on high-return items: the share whose readout sign follows the donor (`mirror`), the share that changes
(`same-side`), and for the unsteered donor prompts themselves (the text-level ceiling).

- **Supports the plan:** at some layer the mirror patch flips the readout on at least 80% of the high-return items
  of the report half whose donor prompt itself reads the other way, with the layer chosen on the selection half,
  and the same-side patch changes at most 10%.
- **Kills the site:** the best layer's flip share is under 30%.
- In between: partial; report the layer profile.

## Experiment 4 (GPU, thinking off): does the readout agree with generation?

Real greedy generation (batch 32, 80 new tokens) for: unsteered; the mirror, same-side and shift patches at the
selected layer; the mirror patch at two other layers (one where the effect is partial). Compare the parsed choice
with the sign of y on the same items and edits.

- **Supports the plan:** agreement of at least 95% on items with |y| >= 1, and the mirror patch's effect on the
  share choosing far differs by at most 10 points between readout and generation.
- **Against:** agreement under 90% on items with |y| >= 1. Then controls must be run by generation.

## Experiment 5 (GPU, thinking off): can the analysis tell a horizon change from a choice push?

Two manipulations whose nature is known: the `shift+` / `shift-` donor patches at the selected layer (a horizon
change of 0.2 decades), and the choice direction (fitted on the extraction split at the last prompt token)
added at the last prompt token and the reply's opening tokens, at layers 20, 26, 32, 38, 44 and strengths
+/- 0.05, 0.1, 0.2, 0.4 of the typical norm. Each arm goes through the free-plateau fit and three shares:
far chosen among `both` items with r* < 7% (the return threshold), among `near_only` items with l <= -0.2 (the
lower plateau), and among high-return `both` items (the upper plateau).

- **Supports the plan:** the shift patches move the fitted switch point in opposite directions by at least 0.10
  decades each way while each of the three shares changes by at most 10 points; and some choice-direction arm
  changes at least one of the three shares by 25 points or more.
- **Against:** the two kinds of manipulation cannot be told apart by these numbers.

## Experiment 6 (GPU, thinking on): does a patch at the prompt survive the reasoning?

24 high-return verification prompts (the first 12 with l < 0 and the first 12 with l > 0 in bank order that have a
mirror donor, six of each option order), thinking on, sampled decoding as in the full run (seed 0), 4,096 new
tokens at most. Arms: unsteered; the mirror donor prompt itself; the mirror patch at the layer selected in
experiment 3 (horizon-token indices recomputed for the thinking-on input); the same-side patch. Score the choice,
and which horizon number appears in the reasoning (recipient's, donor's, both, neither) by string search, with all
24 patched replies read by hand.

- **Supports the plan's confirmation phase:** the choice follows the donor on at least 18 of 24 and the reasoning
  states the donor's horizon, not the recipient's, in at least 18 of 24.
- **Against:** the choice follows the donor on 6 or fewer of 24. Then the thinking-on confirmation is dropped.

## Added while the GPU is rented (not one of the six; a pilot of the plan's main experiment)

Experiment 7: add a fitted horizon direction (from experiment 1) at the horizon's tokens, at the selected layer
and two neighbours, at several sizes, with 19 random directions of the same size. Reported as a pilot: the sizes
and layers are not fixed in advance.

## Cost

One rented A100 80 GB, about two to three hours, under $10.

## Amendment 1 (2026-11-27, 12:35 UTC; the rented machine is still installing, no GPU result exists yet)

Two of the rules above measure the wrong thing. They were noticed while writing the analysis script, before any
data from experiments 3 to 7. Both versions will be reported.

- **Experiment 4.** "The mirror patch's effect on the share choosing far" is near zero by construction: the mirror
  turns as many items toward far as toward near. The rule is replaced by: the share of high-return items whose
  choice follows the mirror donor differs by at most 10 points between readout and generation, and so does the
  change in the share choosing far under each shift patch.
- **Experiment 5.** A shift of the horizon by 0.2 decades moves items with |l| < 0.2 across the boundary, so the
  "upper plateau" and "lower plateau" shares as defined would change by construction. The three shares are
  restricted to items a 0.2-decade shift cannot move across the boundary: `both` items with r* < 7% and
  l >= 0.25; `near_only` items with l <= -0.25; high-return `both` items with l >= 0.25. The fitted plateaus (lo,
  hi) are reported beside them. The 10-point and 25-point thresholds are unchanged.

## Amendment 2 (2026-11-27, 12:58 UTC; made AFTER seeing experiment 3's layer profile on the selection half)

Experiment 3's selection rule ("the layer with the largest flip share on the selection half, the smallest on a
tie") returned layer 1: the flip share is 1.00 at layers 1 to 7 and at least 0.98 through layer 25, then falls
(0.93 at 28, 0.65 at 30, 0.09 at 33, 0.00 from 40). A patch at layer 1 is close to rewriting the tokens, so layer 1
alone says little about editing the model's internal state. The pre-registered layer is kept for every rule, and
these are added, chosen from the selection-half profile only:

- **layer 13** (the middle of the layers whose selection-half flip share is at least 0.95, which are 1 to 26) and
  **layer 26** (the last of them).
- Experiment 4: generation for the mirror, same-side and shift patches at layers 13 and 26 as well.
- Experiment 6: the mirror patch at layers 13 and 26 as well as layer 1, and the same-side patch at layers 1 and
  26. The 18-of-24 and 6-of-24 thresholds are applied to each layer separately; the plan's question (does an edit
  of internal state at the prompt survive the reasoning) is answered by layers 13 and 26, not by layer 1.
- Experiment 7 (the pilot): layers 13, 20 and 26 in place of "the selected layer and two neighbours". Layer 20 is
  where experiment 1's probe at the last horizon token read the horizon best.

Order on the machine is also changed: experiment 7 runs before experiment 6, which takes about two hours.
