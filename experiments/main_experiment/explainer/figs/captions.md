# Draft captions for the report (main run: Gemma 4 31B, thinking off, layer 20, `t0_eval_s1`)

The figures have no titles; the first sentence of each caption carries the message (it was the plot title in the
explainer). Detail sentences follow `../index.html`. Numbers come from `numbers.json` and the report cards in
`../../reports/` (`main_20261204*.json`); rerun `make_figs.py` if the cards change.

Include the PDFs at their natural size (`\includegraphics{figs/fig_arms.pdf}`, no `width=`): they are drawn at
6.5 in (main text) or 5.5 in (appendix), so the 8.5 pt type prints at 8.5 pt.

## Main text (6.5 in)

**`fig_patch_layers.pdf`.** Patching in a mirror prompt's activations shows which tokens hold the horizon, layer by
layer. Up to layer 16 the number's tokens carry it (95–100% follow the donor); at layers 20–28 the last token
(" years") carries most of it (58–64%) and the number's tokens little (20–25%); from layer 35 on, patching any horizon
token no longer moves the answer. 114 prompts where the mirror and the original read differently. Black: patch all horizon tokens (every
layer). Dark grey: only the number's tokens. Indigo: only " years" (every 4th layer, plus 31 and 32).

**`fig_arms.pdf`.** The centroid edit steers like a rewritten prompt; the nulls do not. Share of answers that follow
the target horizon, pooled over 25 targets and 70 pairs (2,968 counted prompt–target pairs). Bars: 95% pair-bootstrap
intervals. Grey dots: the 19 draws of each replace-sized null. Dotted line: 50%.

**`fig_psychometric.pdf`.** The fitted line is right far from the boundary and blurry near it; the centroid edit is
nearly as sharp as the text rewrite. Share choosing far, binned by the target's distance from the far option's delay
(0.1-decade bins with at least 40 pairs; high-return prompts). A perfect edit is a step at 0. Shaded: |distance| < 0.2,
not counted in the follow rates.

**`fig_distance.pdf`.** The curve beats the line close to the boundary. Follow rate by distance of the target from the
decision boundary (counted pairs per bin: 532, 532, 752, 644, 452), with 95% pair-bootstrap intervals.

## Appendix (5.5 in)

**`fig_push.pdf`.** The edit moves the horizon; it is not a general push toward "far". **(a)** Low-return prompts (the
far option is barely better), targets that make far pay in time: a push toward far would raise this share; 208 counted
pairs. **(b)** Targets on the same side as the prompt's own horizon: the answer should keep its side.

**`fig_per_target.pdf`.** Per target, the edit tracks the rewrite, including where the rewrite itself falls short.
Follow rate per target (70 pairs; 74–140 counted pairs per target). Grey band: range of the 19 random replace-sized
nulls.

**`fig_direction.pdf`.** Crossings by direction. Crossing pairs (the target is on the other side of the delay from
the prompt's own horizon), split by which way the answer should move: circles toward far, squares toward near. 95%
pair-bootstrap intervals.

**`fig_damage.pdf`.** Most steering for the least damage: the centroid edits sit with the per-prompt patch. Damage is
the median KL divergence, on the tokens after the edit, between the edited model and the model that read the target
in the text, in units of how much a legitimate rewrite changes those tokens (60 prompts × 25 targets each). No arm
made any prompt unhealthy (label mass ≥ 95% of the rewrite's). Hollow marker: the size-matched line.

**`fig_geometry.pdf`.** The centroid curve is far from straight: the least-squares line explains 38% of the
centroids' spread, and the round numbers stick out. Distance of each target's centroid from the line through all 25
(layer 20; adjacent centroids are 9–39 apart and replace's mean step is 34). Indigo: 1, 2, 10 and 100 years.
