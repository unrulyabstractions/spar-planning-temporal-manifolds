# Evidence for the completion plan: rounds 2 to 6 (2026-11-29)

Plan, rules and amendments: `PLAN2.md`. Scoring: `analyze2.py`; its full output is `results/analysis2.txt`.
Round 1 is in `RESULTS.md`. Everything is Gemma 4 31B, thinking off, bank template, unless stated. "Follows" is the
share of (prompt, target) pairs whose readout sign matches the target horizon, on the 62 high-return report-half prompts.

## Verdicts by the pre-set rules

| Exp | Question | Result | Verdict |
|---|---|---|---|
| 8 | Does any direction fitted from the extraction split shift the switch point? | No arm shifts it; text rewrite D = -0.405 | AGAINST |
| 9 | Relative-target centroids at the last horizon token: replacement (rule 1), small shifts (rule 2) | replace 0.63, moveto 0.37 at layer 26; curve shift -0.020 | UNDECIDED / AGAINST |
| 10 | Donor patch on two other prompt templates | prose: 100% at layers 1-28; prose_first: 100% at layers 1-22 | SUPPORTS (both) |
| 11 | Donor patch on Qwen3-8B and Qwen3-32B | behaviour gap 49.9 and 39.7 points; 50 required | NOT SCORED (both) |
| return check | Is the patch a horizon change or a push toward "far"? | low-return prompts patched to "far fits": far 6.2% (n=16); high-return 89.2% (n=74) | horizon change (descriptive) |
| 12 | Does a partial patch between two rewrites behave like an intermediate horizon? | gap -0.01 to +0.08 against the text's 0.65, layers 1-28 | size geometry ABSENT along chords |
| 13 | Thinking on, 60 prompts: does the all-token patch decide the answer? | layer 13: 59 of 60 follow, 60 state the donor's number; layer 26: 57 of 60, 60 | SUPPORTS (both) |
| 14 | Absolute-horizon centroids at layer 20: interpolation; curve against fitted line | left-out targets 86.2% against 87.4%; replace - fitline +7.2 [4.1, 11.1] | interpolates; curve vs line UNDECIDED |
| 15 | Curve displacement against a size-matched straight step and controls | 87.2% against 81.7% (+5.5 [2.9, 8.1]); random 51-57%; shuffled 52-66% | UNDECIDED |
| 16 | 9a on Qwen3-32B at layers 40, 44 (descriptive; precondition not met) | layer 40: own 69.3%, replace 69.7%, moveto 66.2%, no edit 48.9%, text 72.0%; recovered 1.02 / 0.85 | "consistent with Gemma" by the wording fixed in round 6 |

## What the rounds add up to

1. The donor patch at the horizon tokens is the working intervention. It holds on three templates, with thinking on
   (60 prompts), and it respects the model's return threshold, so it changes the horizon the model reads and does not
   push toward one option.
2. With thinking off, from about layer 20 of 60 the last horizon token (" years") carries the horizon. There the
   average activation per absolute horizon (25 targets, 0.1 decades apart, from the selection half) forms a curve, and
   putting a prompt on a point of that curve sets its horizon as well as the per-prompt patch does (replace 87.4%,
   moveto 87.2%, own 86.3%, text 90.4%, no edit 53.5%), including for horizons left out of the curve (86.2%).
   About 8 principal components are needed (1 / 2 / 4 / 8 components recover 0.47 / 0.56 / 0.78 / 1.02).
3. A straight step along the centroids' fitted line, sized per prompt, reaches 81.7%. The curve is ahead by 5.5
   points with an interval that excludes zero, which is below the 10 points the rule required. So "a curve is needed"
   is not shown; "the horizon is readable and writable at this token, mostly along one direction" is.
4. The directions fitted earlier from the extraction data do not shift the horizon (experiment 8), and neither do
   chords between two rewrites (experiment 12).
5. With thinking on, an edit at the last horizon token alone does nothing: 0 of 60 follow at layer 26, and all 60
   replies state the prompt's own number. Patching the number tokens alone makes all 60 replies state the donor's
   number; 51 answer and all 51 follow, and 9 run to the 4096-token limit, re-reading the constraint and suspecting a
   typo (hand-read). The reasoning restates the horizon from the number tokens. So the centroid edit of point 2, which
   lives at the last token, cannot be expected to survive reasoning; that was not run (see below).
6. Second model, described only: on Qwen3-32B the all-token patch flips 94 to 100% at layers 1 to 32 of 64, and the
   last token takes over at layer 40 (72%), which is later in relative depth than Gemma (0.63 against 0.33). At layer
   40 the centroid replacement matches the per-prompt patch (69.7% against 69.3%; text 72.0%).

## Caveats

- Post-hoc items are labelled in PLAN2.md: the pooled fit, the crossing / same-side split, experiments 9a to 16 were
  each designed after seeing the previous result. Their rules were written before their own data.
- Experiments 9 and 9a on Qwen3-32B at layers 21 and 28 are uninformative: those layers were fixed before the profile
  was known and lie before the last token carries the horizon (the per-prompt patch itself moves 49% to 54-57%).
- Both Qwen models miss the behaviour precondition, Qwen3-8B by 0.1 point. Nothing on them is a scored result.
- One model family carries every scored claim. Sixty-two report-half prompts; the deep-side clause of the original
  shift rule cannot be met at that size (Amendment 1).
- Thinking-on runs use sampled decoding, seed 0, one sample per prompt.

## Not run

- The centroid edit with thinking on (reason in point 5, and the credit ran out with no top-up possible).
- Experiments 14 and 15 on a second model or template; 9a ran on the prose template only (layer 20: 0.98 / 1.00).

## Cost

One H100 at $1.735 per hour from 11:58 to 20:33 UTC, about $15 by rate times hours (not from an invoice).
Instance 63165958 destroyed at 20:33 UTC; `vastai show instances` lists none; credit left $3.33.
