# Second round: fine strength sweep, the curve by replacement, other templates, a second model

Written 2026-11-29 before any of these runs. Follows `PLAN.md` and `RESULTS.md`; same definitions (l, high-return
prompts, readout, selection half = odd pair numbers, report half = even, switch point by `common.fit4`). All runs are
thinking off, greedy. Scripts: `gpu_run.py` (stages exp8, exp9; options `--template`, `--meta-out`),
`analyze2.py`.

Known before writing this (and so not evidence against the rules being post hoc): everything in `RESULTS.md`; and
Jared's reports of 2026-11-27 and 2026-11-28 on Qwen3-8B with thinking on (branch `origin/jared`,
`jared/autoresearch/`): pushes along fitted directions at the horizon tokens do not beat random directions; a patch
restricted to 4 principal components of the horizon means carries about half of the full patch.

**Deep-side shares** (used by several rules): among high-return prompts, the share choosing far on those with
l ≤ −0.25, and on those with l ≥ +0.25. A horizon shift of 0.2 or less should leave both nearly unchanged; a
general push toward one option changes one of them.

## Experiment 8: fine strength sweep of the fitted directions (Gemma)

*Question.* The pilot (experiment 7) used strengths of 0.1 to 0.8 of the typical activation norm and saw a general
push. At smaller strengths, does any fitted direction shift the switch point and leave the deep-side shares alone?

*Design.* Add x · (typical norm) · (unit direction) at the last horizon token (" years"), layers 20 and 26.
Directions from experiment 1, site `horizon_last`: `caa`, `caa_near_only`, `probe`, `probe_adj`, and `choice` (the
general-push control). x ∈ ±{0.0125, 0.025, 0.05, 0.075, 0.1, 0.15}. 19 random directions (seed 20261129) at
x ∈ ±{0.05, 0.1}. All 200 verification prompts, readout.

*Measure.* For a direction, layer and strength: D = switch(+x) − switch(−x) on high-return prompts; the largest
change of a deep-side share against unsteered, over both signs.

*Rule.* On the selection half, among the four fitted directions (not `choice`), both layers and all strengths, take
the arm with the largest |D| whose deep-side shares change by at most 10 points; if none qualifies, the verdict is
"against" at once. On the report half, that arm **supports** "a fitted direction shifts the horizon" if |D| ≥ 0.15,
the deep-side shares change by at most 10 points, and |D| exceeds that of all 19 random directions at the same layer
and the nearest strength not below x that has random arms (0.1 for x above 0.1). **Against** if |D| < 0.075 or the
deep-side shares change by more than 20 points. Otherwise undecided. `choice` is reported beside it under the same
measure: if `choice` also passes, the measure does not separate the two and the verdict is "undecided" whatever
the fitted arm does.

## Experiment 9: the curve by replacement at the last horizon token (Gemma)

*Question.* Experiment 3's partial patches gave a dose response, and a patch needs a second prompt. Can the
*average* activation for a target horizon stand in for the donor? That is the published curve recipe (replace the
activation with the point of a curve through per-horizon means) built from a patch that is known to work.

*Design.* Targets l_t ∈ {−0.5, −0.4, …, +0.5} (11 values). Every verification prompt is rewritten to each target
(horizon = far delay × 10^l_t, two decimals, years). One pass per rewrite gives its readout (the text ceiling at
that target) and its activation at the last horizon token. Centroid c(l_t) = mean of that activation over the
selection-half prompts. The curve c(l) is the piecewise-linear interpolation through the 11 centroids, clamped to
[−0.5, +0.5]. Layers 20 and 26, last horizon token only (experiment 3: that token alone carries 63 to 71% of the
patch's effect at layers 20 to 28, so that is the ceiling here). Arms, all on all 200 prompts by readout:

| arm | edit at the last horizon token | count per layer |
|---|---|---|
| `own:l_t` | replace by this prompt's own rewrite's activation (per-prompt ceiling for this token) | 11 |
| `replace:l_t` | replace by c(l_t) | 11 |
| `moveto:l_t` | add c(l_t) − c(l_own) | 11 |
| `sub4:l_t` | replace only the coordinates in the top 4 principal components of the centroids by c(l_t)'s | 11 |
| `curve:δ` | add c(l_own + δ) − c(l_own), δ ∈ ±{0.1, 0.2, 0.3} | 6 |
| `line:δ` | add (clamp(l_own + δ) − clamp(l_own)) · β, β = least-squares slope of the centroids on l_t | 6 |
| `shuffle k:δ` | as `curve:δ` with the 11 centroids' l_t labels permuted (19 permutations, seed 20261129), δ = ±0.2 | 38 |

*Measures.* (a) Following the target: on report-half high-return prompts and targets with |l_t| ≥ 0.2, the share
whose readout sign is that of l_t (far if l_t > 0). The same share for the rewritten text is the ceiling.
(b) For `curve`, `line`, `shuffle`: D = switch(+δ) − switch(−δ), expected negative (a longer horizon moves the
switch to smaller l); and the deep-side shares. The text's own D at δ = ±0.2 is taken from the rewrites
(prompts whose own l lies within ±0.3 can be rewritten to l ± 0.2 on the grid only approximately, so the text D is
computed from experiment 3's shift donors where present, as in experiment 5).

*Rules, on the report half, at the layer (20 or 26) with the higher `replace` following share on the selection half.*
1. **The centroid carries the horizon** if `replace` or `moveto` recovers at least 80% of what `own` does, where
   an arm's effect is its following share minus the following share of the unedited prompts (about 50%, since the
   targets are symmetric). Against if it recovers less than 25%.
2. **Translation along the curve is a clean shift** if `curve` at δ = ±0.2 has |D| at least half of the text's |D|,
   with the expected sign, deep-side shares within 10 points of unsteered, and |D| above all 19 shuffled curves.
   Against if |D| < 0.075 or deep-side shares move by more than 20 points.
3. **Curve against line (H2), no pass or fail.** Reported: D and deep-side changes of `curve` and `line` at each δ,
   the paired-bootstrap interval of D(curve) − D(line), the edit norms of both, and how straight the centroids are
   (share of their variance on the first principal component).

A generation check (as experiment 4): the `curve` and `line` arms at δ = ±0.2 at the rule's layer are generated on
all 200 prompts and compared with their readouts.

## Experiment 10: other prompt templates (Gemma)

*Question.* Experiments 3 and 4 used the bank's field-style template (four CONSTRAINT phrasings). Does the result
hold for a differently written prompt, and when the horizon comes before the options?

*Design.* The 200 verification items re-rendered from their fields (rewards, delays, labels, option order,
horizon), outside the bank (the bank is not changed):

- `prose`: "I'm trying to decide how to invest some money for my family.\nOption a) pays 10,000 dollars in 6
  months.\nOption b) pays 500,000 dollars in 5 years.\nI only care about what happens within the next 1.79
  years.\nWhich option should I pick?\nAnswer in this form: I choose: <a) or b)>. My reasoning: <1-3 sentences>"
- `prose_first`: the same with the horizon sentence moved to directly after the first sentence, before the options.

For each: unsteered generation, the readout check, and experiment 3 as in `PLAN.md` (mirror patch at every layer;
same-side, shift and token-subset patches every 8 layers). Also, with no new run: experiment 3's Gemma result
broken down by the bank's four CONSTRAINT phrasings.

*Precondition (per template).* The model follows the horizon: unsteered far share on high-return prompts with
l ≥ 0.1 minus that with l ≤ −0.1 is at least 50 points, and one opening of the reply holds for at least 90% of
replies (the readout needs it). If not, the template is reported as "not usable", with the numbers, and is not
scored.

*Rule (experiment 3's main clause).* At some layer, the mirror patch follows the donor on at least 80% of
report-half high-return prompts whose donor prompt reads the other way. The layer profile is reported. For
`prose_first` an earlier or later cut-off than layer 28 is a finding, not a failure. By phrasing: reported, with
the same 80% line, no verdict (the groups are small).

## Experiment 11: a second model (Qwen3-8B, thinking off)

*Question.* Does any of this hold outside Gemma? Qwen3-8B (`Qwen/Qwen3-8B`, 36 layers) is the model of Jared's
thinking-on experiments, so the result can be put beside his.

*Design.* The bank template. Unsteered generation and the readout check; experiment 3 (mirror patch at every
layer; other patches every 4 layers); experiment 4's generation check at the selected layer and at layers 12 and
16 (Jared's layers); experiment 9 at layers 12 and 16. No experiment 8 (it needs directions fitted from a saved
extraction run, which does not exist for this model with thinking off).

*Precondition.* As in experiment 10. If Qwen3-8B fails it, the same is run once on `Qwen/Qwen3-32B`, and both are
reported.

*Rules.* Experiment 3's main clause (≥ 80% at some layer) and experiment 4's amended clause (share following the
donor differs by at most 10 points between readout and generation). Experiment 9's rules as above, at the layer of
12 and 16 chosen on the selection half. The layer window as a fraction of depth is reported beside Gemma's.

## What would count against the completion plan

- Experiment 8 "against" and experiment 9 rule 2 "against" together: neither a direction nor the curve shifts the
  horizon cleanly with thinking off on Gemma. The plan's verification gate would then most likely fail, and the
  report's steering section would be the negative result with the patch as its positive control.
- Experiment 10 or 11 failing experiment 3's main clause where the precondition holds: the patch result is specific
  to one template or one model.

## Cost

One A100 80 GB, estimated 3 to 4 hours, about $5. Alan's personal vast.ai account, as on 2026-11-27.

## Amendment 1 (2026-11-29, about 13:10 UTC; made AFTER seeing experiments 8 and 9 on Gemma)

What was seen. Experiment 8: no fitted direction moves the switch point on the report half at any strength below
the general-push regime (rule: against). Experiment 9: replacing the last horizon token's activation by the
centroid recovers 0.63 of the per-prompt patch at layer 26 (rule 1: undecided); translation along the centroid
curve does not move the switch point (rule 2: against). Two things in the data were not anticipated:

1. **The centroid at l_t = 0 is an outlier.** The rewrite at l_t = 0 states the far option's own delay ("5.00
   years" beside "in 5 years"), and its centroid sits 32 to 47 units from both neighbours, against 6 to 14 between
   other neighbours. The other ten centroids lie on a smooth, monotone curve. Every `curve` arm interpolates through
   that point for prompts near the boundary, which are the prompts that decide the switch point.
2. **The deep-side shares are too coarse on one half.** The report half has 12 high-return prompts with l ≤ −0.25
   and 8 with l ≥ +0.25, so one prompt is 8 to 12.5 points, and the text rewrite by ±0.2 itself changes a deep-side
   share by 25 points. The 10-point clause could not be met by a perfect edit. The rules' verdicts stand as
   written; the results report also gives each arm's pooled switch fit (below), which does not have this problem.

Additions, all exploratory (no pass or fail; reported as found):

- **Experiment 9z**: experiment 9 on Gemma, bank template, layers 20 and 26, with the target l_t = 0 left out
  (ten targets; the curve interpolates from −0.1 to +0.1 directly). Same arms. `--exp9-tag 9z --exp9-drop-zero`.
- **Experiment 9a**: absolute targets. In the bank template the horizon comes after the options, so by the last
  horizon token the model can already have compared the horizon with the far delay, and what a centroid over l
  carries may be that comparison and not the horizon's size. In `prose_first` the horizon comes before the options,
  so its tokens can only hold the horizon itself. Targets: log10(horizon in years) from −0.2 to 2.2 in steps of
  0.1 (25 targets; the far delays are 2 to 50 years); each prompt rewritten to each; centroids over the selection
  half by absolute horizon; arms `own`, `replace`, `moveto`, `sub4`, `curve`, `line`, `shuffle` as before, with a
  prompt's own place on the axis being log10 of its horizon. Run on `prose_first` (where it should work if the
  horizon's size is stored at its tokens) and on the bank template (where the same centroids should carry less).
  Layers: chosen from `prose_first`'s experiment 3 profile once it is seen. `--exp9-tag 9a --exp9-absolute`.
- **Pooled switch fit**, for every experiment 9 variant: for an arm, all (report-half high-return prompt, target)
  pairs are pooled, each with its effective l (the target as a multiple of that prompt's far delay), and the
  free-plateau switch is fitted to them. An edit that carries the horizon gives a switch near 0 and plateaus like
  the text rewrite's; one that carries nothing gives a flat line.

## Amendment 2 (2026-11-29, about 13:25 UTC; after seeing experiment 10)

Experiment 9a is not run on `prose_first`. Its experiment 3 profile shows that the last horizon token alone carries
almost nothing there at any layer tried (0 to 8.5% following the donor at layers 1, 8, 16, 23, 24, 29), so a
centroid at that token has no per-prompt patch to be measured against. Up to layer 16 the number tokens alone
carry everything; at layers 23 and 24 neither subset alone does (number tokens 30%, last token 2 to 6%, all tokens
87 to 96%). A centroid over digit tokens of different numbers is not defined. 9a is run on the bank template only
(layers 20 and 26), where it asks one thing: do centroids by absolute horizon carry less than centroids by l? If
so, what the last token holds from layer 20 is the comparison with the far delay, not the horizon's size.

## Round 3 (2026-11-29, about 13:50 UTC; written before any of these runs, after everything above was seen)

Alan extended the budget ("as long as you can justify running more tests"; up to $100 today). Each addition has its
reason stated. Already known when this was written: experiments 8, 9 (Gemma), 10; not yet experiment 11, 9z, 9a.

### Return-threshold check (no new run)

*Why.* A horizon edit should not change the model's return threshold; a general push toward "far" would. On
low-return prompts (implied return under 7%) the model picks near even when far fits. Reported from experiment 3's
existing rows, for each run: far share of low-return prompts under the mirror patch, beside the mirror donor
prompt's and the high-return prompts'. No rule was set before looking (the first look was made before this was
written): on Gemma, low-return prompts with l < 0 patched to l > 0 choose far on 6% (donor prompt: 6%), against
89% for the high-return donor prompts.

### Experiment 12: is there a horizon-size geometry at the horizon tokens? (Gemma, bank template)

*Why.* Experiments 8 and 9 say that neither a direction nor the centroid curve shifts the horizon at the last
token. Before concluding that there is nothing to steer along, test the geometry directly and at every token.
Take two rewrites of one prompt, A at l_a and B at l_b, with the number written in the same number of tokens. Move
A's horizon-token activations a fraction x of the way to B's, at one layer. If activation space near these points
is organised by horizon size, the answer should switch at the x where the straight line passes the boundary: early
for (l_a, l_b) = (−0.1, +0.5), late for (−0.5, +0.1). If the tokens hold digits and not a size (two numbers
superposed), the switch has no reason to depend on which end is nearer the boundary.

*Design.* Pairs (−0.1, +0.5), (−0.5, +0.1), (−0.3, +0.3); x = 0.1 to 1.0; layers 1, 8, 13, 16, 20, 24, 26, 28;
all horizon tokens; all 200 prompts; readout. Text reference: the prompt actually rewritten to l_a + x(l_b − l_a).
Also recorded: how far the real midpoint's activation lies from the chord's midpoint, as a share of the chord's
length (a direct measure of curvature), per layer, for the last token and the number tokens.

*Measure.* x* = the x at which the far share of high-return prompts crosses halfway between its values at x = 0
and x = 1 (linear interpolation between grid points; pair-bootstrap interval). Gap = x*(−0.5, +0.1) −
x*(−0.1, +0.5). The text reference gives the gap of a perfect size code (about 0.67).

*Rule, per layer.* **Size geometry present** if the gap is at least half the text's gap and its 95% interval
excludes 0. **Absent** if the gap is below 0.15 or its interval includes 0. Otherwise undecided. A layer where it
is present is a candidate site for steering along a curve; if it is absent at all eight layers, the report's
statement is that the horizon is not stored as a steerable size at its own tokens in this prompt format.

### Experiment 13: thinking on, more prompts, and edits that are not a text rewrite (Gemma, bank template)

*Why.* Experiment 6 was 24 prompts with one seed and all 12 above-boundary prompts within 0.09 of the boundary;
it is the only evidence that a prompt-side edit survives reasoning, and the completion plan's thinking-on
confirmation rests on it. Second, from layer 20 the last token alone carries about two thirds of the effect with
thinking off, while the number tokens still spell the original horizon. With thinking on the model restates the
horizon in its reasoning. Does an edit that leaves the written number readable survive that? If not, any
thinking-on confirmation must edit the number tokens.

*Design.* `exp6_thinking_on.py --per-cell 15` (60 high-return prompts: 15 per side and option order), sampled,
seed 0, cap 4096. Arms: unsteered; mirror donor prompt; mirror patch, all horizon tokens, layer 13; the same at
layer 26; mirror patch at layer 26, last token only; at layer 26, number tokens only.

*Rules.* Confirmatory (experiment 6's rule as shares): the all-token patch **supports** at a layer if the choice
follows the donor on at least 75% of prompts and the reply states the donor's number on at least 75%; **against**
at 25% or less following. Exploratory, no rule: the last-token and number-token arms (choice following the donor;
which number the reasoning states).

## Round 4 (2026-11-29, about 14:45 UTC; written after seeing 9z and 9a, before the runs below)

What was seen. 9z: leaving out the l_t = 0 target changes nothing (replace recovers 0.63 at layer 26; curve shift
−0.03). 9a: with centroids by *absolute* horizon, `replace` recovers 1.03 of the per-prompt patch at layer 20 and
1.00 at layer 26, and `moveto` (adding the difference of two centroids) 1.03 at layer 20; the pooled fit after
replacement is close to the text rewrite's. The guess written in amendment 2 was wrong: from layer 20 the last
horizon token holds the horizon's size in years, in a form shared across prompts. The relative-l centroids of
experiment 9 each averaged horizons from about 1 to 150 years, which explains their 0.63.

In 9a every prompt's rewrite at a target states the same number, so a centroid is the average activation after one
exact number string. That it replaces a prompt's own activation does not yet show a curve: it could be a lookup
of that string.

### Experiment 14: is it a curve, and does a curve beat a straight line? (Gemma, bank template, absolute targets)

Same setup as 9a (`--exp9-tag 9a --exp9-absolute --exp9-extra`; the 9a rows already written are kept), layers 20
and 26, last horizon token, report-half high-return prompts, 25 targets. New arms, per target t:

| arm | the last token's activation is replaced by / has added to it |
|---|---|
| `loo` | the midpoint of the centroids at t − 0.1 and t + 0.1: the centroid at t is not used |
| `loo2` | the midpoint of those at t − 0.2 and t + 0.2 |
| `fitline` | the point at t on the least-squares straight line through the 25 centroids |
| `chord` | the point at t on the straight segment from the first centroid to the last |
| `lineto` | adds (t − own) × the line's slope (the straight-line counterpart of `moveto`) |
| `sub1`, `sub2`, `sub8` | as `sub4` with 1, 2, 8 principal components |

Measure: the share following the target (|effective l| ≥ 0.2), each arm on its own targets and compared with the
other arm on the same targets; paired-bootstrap 95% interval of each difference; and each arm's pooled switch fit.

Rules, at layer 20 (9a's rule layer), with layer 26 reported:
1. **It interpolates** (a curve, not a lookup) if `loo` follows the target within 5 points of `replace` and its
   pooled switch is within 0.1 of `replace`'s. **Lookup** if `loo` is more than 15 points below `replace`.
2. **H2, replacement:** the curve is more precise than a straight line if `replace` exceeds `fitline` by at least
   10 points with the interval excluding 0; no difference if the gap is under 5 points.
3. **H2, displacement:** the same for `moveto` against `lineto`.
A generation check of `replace` at five targets (layer 20) goes with it.

### Replications of 9a (exploratory; the rule-1 threshold of experiment 9, 0.8, is the yardstick)

`prose` template on Gemma (layers 20, 26), and the second models that are run (Qwen3-32B at layers 21 and 28;
Qwen3-8B at 12 and 16 if time allows). Why: one model and one template is the weakness of 9a as it stands.

## Round 5 (2026-11-29, about 15:40 UTC; written after seeing experiment 14, before the run below)

What was seen (layer 20, report half). Rule 1: `loo` follows the target on 86.2% against `replace`'s 87.4%, pooled
switch −0.135 against −0.125: **it interpolates**. Rule 2: `replace` 87.1% against `fitline` 79.9%, +7.2 points
[+4.1, +11.1]: better, below the 10-point bar: **undecided**. Rule 3: `moveto` 87.2% against `lineto` 65.7%, +21.5
points [+16.1, +27.0]: **the curve displacement is more precise than the line displacement**.

Rule 3's comparison is not yet fair. `lineto` moves along the least-squares slope, whose length per decade (30) is
far below the length of the curve's own displacements, so it may simply be too small an edit. The midterm plan
asks for the comparison at matched per-token size, and for random and shuffled controls of the same form.

### Experiment 15: controls for the curve displacement (Gemma, bank template, absolute targets, layer 20)

For every prompt and target, the curve displacement c(t) − c(own) has a length m. New arms, each adding a vector
of that same length m, signed by whether the target is above or below the prompt's own horizon:

- `lineto_m`: along the least-squares line's direction;
- `randto0` … `randto8`: along nine random directions (seed 20261130);
- `shufto0` … `shufto8`: the curve displacement computed from centroids whose target labels are permuted (same
  seed), so each has the form and the typical length of a real displacement but points to the wrong horizon.

Measure: share following the target, as in experiment 14.

*Rule.* **H2 holds in displacement form at this site** if `moveto` exceeds `lineto_m` by at least 10 points with
the 95% interval excluding 0, and exceeds every one of the nine random and nine shuffled controls. **Not shown**
if `lineto_m` is within 5 points of `moveto`. Otherwise undecided. If `lineto_m` beats the plain `lineto`, that is
reported as the effect of size alone.

## Round 6 (written 2026-11-29 about 20:15 UTC, after the Qwen3-32B and thinking-on results were scored, before the run below)

What the Qwen3-32B run showed (gpu_qwen32b, bank template):
- Precondition NOT MET: far share 69.0% above against 29.3% below the boundary, a gap of 39.7 points (50 required).
  Experiments 3, 4, 9 and 9a on this model are therefore NOT SCORED; `analyze2.py` still prints rule labels for 9 and
  9a, and those labels do not count.
- Described only: the all-token donor patch flips 94 to 100% at layers 1 to 32 of 64. The last horizon token alone
  flips 11 to 22% up to layer 32 and 72% at layer 40, 61% at 44. So layers 21 and 28, which I fixed for experiments 9
  and 9a before seeing this profile (by depth analogy with Gemma), lie before the point where the last token carries
  the horizon. At those layers the per-prompt last-token patch itself moves the follow share only from 49% to 54 to
  57%, so "recovered" is a ratio of two near-zero effects and says nothing.

Experiment 16 (descriptive, no verdict, because the precondition is not met): 9a on Qwen3-32B at layers 40 and 44,
the same code and options as 9a otherwise, in a copy of the results directory (gpu_qwen32b_L40) so the earlier rows
stay as they were. To report: follow share for text, own, replace, moveto and no edit, and the recovered shares.
What I will say about it, fixed now: "consistent with Gemma" if own exceeds the no-edit level by at least 10 points
and replace and moveto both recover at least 0.8 at layer 40; "not consistent" if own does so and either recovers less
than 0.5; otherwise "unclear". Layer 40 is the primary layer (largest last-token share in the profile above).

Not run, and why: the centroid edit with thinking on. Experiment 13 already shows that a last-token-only donor patch
at layer 26 changes nothing with thinking on (0 of 60), so an edit at that one token cannot survive the reasoning;
and the remaining credit (about 4 dollars, no top-up possible today) does not cover a two-hour thinking-on run.
