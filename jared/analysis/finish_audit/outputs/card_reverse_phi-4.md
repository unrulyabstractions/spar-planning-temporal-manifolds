# Report card: phi-4, experiment pk, layer 13

140 high-return prompts (70 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_exppk`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 83.3% (l >= 0.1, n=54) vs 8.0% (l <= -0.1, n=50): gap 75.3 points | >= 50 points | pass |
| G2 | not found in the run's files | | MISSING |
| G3 | not found in the run's files | | MISSING |
| G4 fitting data | 464 centroid prompts from `/workspace/SPAR/spar-planning-temporal-manifolds/prompt_bank/data/t0_s0`; 7 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  91.2% [ 88.6,  93.5] (n=2968) |  96.1% [ 94.9,  97.2] | +2.91 [+2.61, +3.24] |
| moveto | 25 |  84.5% [ 81.7,  87.0] (n=2968) |  89.4% [ 87.1,  91.5] | +2.33 [+2.02, +2.68] |
| none | 25 |  55.4% [ 51.3,  59.3] (n=2968) |  60.7% [ 56.0,  65.3] | - |
| own | 25 |  91.2% [ 88.6,  93.6] (n=2968) |  96.7% [ 95.4,  97.9] | +2.98 [+2.66, +3.34] |
| text | 25 |  93.5% [ 91.4,  95.4] (n=2968) | - | +3.60 [+3.28, +3.96] |
| sub4 | 25 |  85.8% [ 82.9,  88.3] (n=2968) |  90.5% [ 88.5,  92.4] | +2.38 [+2.08, +2.73] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +35.7 [+31.2, +40.4] | +38.1 [+32.4, +44.0] |
| replace - own | 25 |  -0.0 [ -0.7,  +0.6] |  -0.1 [ -1.5,  +1.4] |
| replace - text | 25 |  -2.3 [ -3.6,  -1.1] |  -1.4 [ -3.4,  +0.5] |
| replace - sub4 | 25 |  +5.4 [ +3.7,  +6.9] |  +7.4 [ +5.5,  +9.2] |
| replace: recovered share of the per-prompt patch | 25 | +1.00 [+0.98, +1.02] | - |
| moveto - none | 25 | +29.0 [+23.7, +34.3] | +30.2 [+24.1, +36.6] |
| moveto - own | 25 |  -6.7 [ -8.5,  -5.0] |  -8.0 [-10.5,  -5.5] |
| moveto - text | 25 |  -9.0 [-11.4,  -6.7] |  -9.4 [-12.3,  -6.4] |
| moveto - sub4 | 25 |  -1.3 [ -2.4,  -0.2] |  -0.5 [ -1.6,  +0.6] |
| moveto: recovered share of the per-prompt patch | 25 | +0.81 [+0.75, +0.87] | - |
| replace - text: (a) low-return far share | 25 |  -1.9 [ -7.7,  +3.5] |  -5.8 [-11.6,  -0.5] |
| replace - text: (b) same-side pairs keeping their side | 25 |  -0.1 [ -1.3,  +1.1] |  +1.7 [ +0.1,  +3.5] |
| moveto - text: (a) low-return far share | 25 |  -5.8 [-10.9,  -1.8] |  -7.2 [-13.8,  -1.8] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +0.4 [ -0.9,  +1.5] |  +0.7 [ -0.9,  +2.4] |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  88.6% [ 83.3,  92.9] (n=1276) |  93.6% [ 89.6,  96.7] (n=1356) |
| moveto |  74.6% [ 67.3,  81.4] (n=1276) |  94.0% [ 90.0,  97.1] (n=1356) |
| own |  88.9% [ 83.3,  93.4] (n=1276) |  93.3% [ 89.2,  96.5] (n=1356) |
| text |  92.9% [ 88.5,  96.5] (n=1276) |  93.7% [ 89.8,  96.5] (n=1356) |
| none |  15.2% [  9.1,  21.8] (n=1276) |  90.9% [ 85.8,  95.0] (n=1356) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  83.7% [ 74.6,  91.1] (n=680) |  94.1% [ 90.9,  97.1] (n=596) |
| moveto |  79.4% [ 68.5,  88.3] (n=680) |  69.1% [ 57.3,  79.2] (n=596) |
| own |  84.9% [ 75.3,  92.9] (n=680) |  93.5% [ 89.3,  96.8] (n=596) |
| text |  87.6% [ 79.8,  94.3] (n=680) |  98.8% [ 97.5,  99.8] (n=596) |
| none |   8.8% [  2.3,  16.5] (n=680) |  22.5% [ 12.4,  32.1] (n=596) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  89.1% [ 85.2,  92.6] |  93.3% [ 90.6,  95.5] |
| moveto |  83.9% [ 80.1,  87.3] |  85.0% [ 81.7,  88.2] |
| own |  89.6% [ 85.7,  93.2] |  92.8% [ 89.9,  95.3] |
| text |  90.9% [ 87.3,  94.2] |  96.0% [ 93.8,  97.8] |
| none |  55.6% [ 51.1,  59.9] |  55.3% [ 50.7,  59.8] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  92.0% [ 88.3,  95.0] (n=1564) |  90.2% [ 86.5,  93.7] (n=1404) |
| moveto |  81.3% [ 77.9,  84.4] (n=1564) |  88.0% [ 83.8,  91.8] (n=1404) |
| own |  91.9% [ 88.2,  95.0] (n=1564) |  90.5% [ 86.6,  94.1] (n=1404) |
| text |  94.4% [ 91.7,  96.7] (n=1564) |  92.4% [ 89.1,  95.5] (n=1404) |
| none |  61.0% [ 55.9,  66.0] (n=1564) |  49.2% [ 43.2,  54.8] (n=1404) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  24.5% [ 12.1,  36.4] (n=208) |  86.7% [ 81.3,  91.3] (n=1630) |
| moveto |  20.7% [ 10.4,  30.3] (n=208) |  85.3% [ 79.2,  90.3] (n=1630) |
| own |  25.5% [ 15.1,  35.7] (n=208) |  87.4% [ 81.7,  92.0] (n=1630) |
| text |  26.4% [ 16.2,  36.4] (n=208) |  89.2% [ 84.6,  93.2] (n=1630) |
| none |  13.5% [  4.3,  23.3] (n=208) |  54.2% [ 43.1,  65.1] (n=1630) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 14.0% |  81.5% [ 78.1,  84.8] |
| moveto | 17.7% |  73.6% [ 70.4,  76.8] |
| own | 14.1% |  81.6% [ 78.0,  85.0] |
| text | 13.3% |  83.0% [ 79.5,  86.3] |
| none | 22.9% |  43.4% [ 37.9,  48.8] |
