# Damage on task prompts for replacement edits (spec, DRAFT 2026-12-01)

## Why the current N6 does not fit

`evaluation/replay_eval.py` measures damage as next-token KL(unedited || edited) over eight neutral texts, edited at
the method's own positions. The main run edits the **" years" token of the task prompt** (and the donor patch edits
all horizon tokens). Neutral texts have no such token, so the edit has nowhere to go. Damage has to be measured on the
task prompts themselves, and there the question changes: the edit *should* change what follows (that is the
horizon change); what it should not do is change it *differently from rewriting the text*.

## Measures (per prompt, arm, target; scalars only, computed on the GPU, stored like the readout)

Let s be the edited token's position (the last horizon token; for the all-token patch, the last token of the span)
and a the answer slot (the position whose logits give the label after "I choose:"). "After the site" means the
positions s .. a-1: their next-token predictions are downstream of the edit, and the answer slot (the effect being
scored) is excluded. The text rewrite to the same target has the same suffix after the horizon span (checked, token
by token), so positions are aligned from the end.

| Name | Definition | Reads as |
|---|---|---|
| `kl_text` | mean over positions after the site of KL(text rewrite \|\| edited) | **excess damage**: how far the edited model is from the model that read the target in the text. 0 = indistinguishable downstream. The main damage number. |
| `kl_unedited` | same positions, KL(unedited \|\| edited) | total change (horizon change + damage); used to match the null's size (below) |
| `kl_text_ref` | same positions, KL(unedited \|\| text rewrite) | what a legitimate rewrite changes; the scale for the two above |
| `label_mass` | p(near label) + p(far label) at the answer slot | health: the edit must keep the answer on the two labels |
| `health` | label_mass(edited) / label_mass(text rewrite) | healthy if >= 0.95 (the runner's rule, 0.95 x reference) |

Optional, subset only (3 targets x 60 prompts; needs one greedy generation of the text rewrite per target):
`nll_reply`, the mean per-token NLL of the text rewrite's own reply (reasoning tokens, answer label excluded) under the
edited model minus under the text-rewrite model. Reads as: does the edited model still "agree" with the reasoning a
real rewrite produces.

## Damage-matched null (the N6 idea, on task prompts)

Size-matched random steps (`randto*`, same length as the edit per prompt) already exist. The damage-matched version
rescales each random draw k by one factor c_k so that its mean `kl_unedited` over a calibration set equals the
headline arm's mean `kl_unedited` (within 10%, `match_scale`, the same bracket-and-bisect as the runner's
`match_strength`). Matching on total change, not on excess damage, makes the null at least as disruptive as the
arm: "does any edit that disturbs the model this much also follow the targets?"

- Calibration set: 20 prompts from the **fitting** data (not the test bank) x 5 targets; one c_k per draw, then fixed.
- Cost: ~8 bisection steps x 19 draws x 100 passes = ~15k passes (~6 min on one H100).

## What gets reported

Per arm: median and 90th percentile of `kl_text` (in units of the median `kl_text_ref`), share of (prompt, target)
with health < 0.95, and, if run, mean `nll_reply` with a pair-bootstrap interval. The damage-matched null family is
ranked like the other nulls in `report_card.py`. Expectations from Alan's results: the per-prompt patch and the
centroid edits should be close to the text rewrite (small `kl_text`); fitted directions at large sizes should show
large `kl_text` (they push without changing the horizon).

## Storage

`damage.jsonl` next to `readout.jsonl`, one row per (exp, arm, layer, where, x), with lists aligned with
`items.jsonl`: `{"exp", "arm", "layer", "where", "x", "kl_text": [...], "kl_unedited": [...], "kl_text_ref": [...],
"label_mass": [...], "health": [...]}`. Scalars only, so it stays small.

Code: `damage.py` (the per-prompt scalars from logits, the scale matching, the summary table) + `test_damage.py`.
The forward passes that produce the logits belong to whichever code path the run uses (Alan's question A1).
