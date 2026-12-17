# Report card: city_values_unitfix, experiment m1, layer 20

114 high-return prompts (84 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 100.0% (l >= 0.1, n=70) vs 0.0% (l <= -0.1, n=44): gap 100.0 points | >= 50 points | pass |
| G2 readout = choice | replace 305/305 agree (100.0%), 305/305 parsed (100.0%); text 305/305 agree (100.0%), 305/305 parsed (100.0%); unsteered 61/61 agree (100.0%), 61/61 parsed (100.0%); 61 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 | not found in the run's files | | MISSING |
| G4 fitting data | 471 centroid prompts from `../prompt_bank/data/t0_s0`; 0 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  99.3% [ 98.8,  99.7] (n=2528) |  99.0% [ 98.4,  99.5] | +9.77 [+7.55, +12.11] |
| moveto | 25 |  88.8% [ 83.7,  93.1] (n=2528) |  89.2% [ 84.3,  93.5] | +6.40 [+4.56, +8.35] |
| none | 25 |  70.7% [ 63.8,  77.2] (n=2528) |  71.2% [ 64.3,  77.7] | - |
| own | 25 |  92.2% [ 88.9,  95.3] (n=2528) |  92.8% [ 89.7,  95.7] | +7.18 [+5.22, +9.24] |
| text | 25 |  99.2% [ 98.4,  99.7] (n=2528) | - | +9.43 [+7.23, +11.76] |
| fitline | 25 |  96.0% [ 94.6,  97.2] (n=2528) |  95.7% [ 94.3,  96.9] | +8.43 [+6.39, +10.61] |
| sub1 | 25 |  79.6% [ 73.6,  85.1] (n=2528) |  80.0% [ 74.1,  85.5] | +3.21 [+2.04, +4.46] |
| sub4 | 25 |  82.9% [ 76.7,  88.5] (n=2528) |  83.4% [ 77.3,  88.9] | +4.29 [+2.97, +5.77] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +28.6 [+22.0, +35.4] | +28.5 [+22.0, +35.4] |
| replace - own | 25 |  +7.0 [ +4.0, +10.3] |  +7.1 [ +4.0, +10.3] |
| replace - text | 25 |  +0.1 [ -0.4,  +0.7] |  +0.2 [ -0.4,  +0.8] |
| replace - fitline | 25 |  +3.3 [ +2.3,  +4.5] |  +3.5 [ +2.3,  +4.7] |
| replace - sub1 | 25 | +19.7 [+14.2, +25.8] | +19.7 [+14.2, +25.7] |
| replace - sub4 | 25 | +16.4 [+10.8, +22.7] | +16.4 [+10.8, +22.7] |
| replace: recovered share of the per-prompt patch | 25 | +1.33 [+1.18, +1.54] | - |
| moveto - none | 25 | +18.1 [+12.8, +23.8] | +18.0 [+12.7, +23.7] |
| moveto - own | 25 |  -3.4 [ -7.2,  -0.4] |  -3.4 [ -7.1,  -0.3] |
| moveto - text | 25 | -10.4 [-15.2,  -6.1] | -10.4 [-15.3,  -6.1] |
| moveto - fitline | 25 |  -7.2 [-11.9,  -3.1] |  -7.0 [-11.8,  -3.0] |
| moveto - sub1 | 25 |  +9.2 [ +6.0, +12.9] |  +9.2 [ +6.0, +12.8] |
| moveto - sub4 | 25 |  +5.9 [ +3.0,  +9.5] |  +5.9 [ +2.9,  +9.4] |
| moveto: recovered share of the per-prompt patch | 25 | +0.84 [+0.70, +0.98] | - |
| replace - text: (a) low-return far share | 25 | -12.0 [-23.7,  +0.0] | -10.9 [-22.7,  +1.2] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +0.2 [ +0.0,  +0.5] |  +0.2 [ +0.0,  +0.5] |
| moveto - text: (a) low-return far share | 25 | -20.7 [-30.8, -10.3] | -20.7 [-30.3, -11.0] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +0.3 [ +0.1,  +0.6] |  +0.2 [ +0.0,  +0.5] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs shuffled curve (replace form) | 19 | 99.3% | 83.6% | 74.8% | 0.05 (0.05) | 99.2%, 83.5%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 88.8% | 83.6% | 74.8% | 0.05 (0.05) | 88.7%, 83.5%, 0.05 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  97.7% [ 96.1,  98.9] (n=740) |  99.9% [ 99.8, 100.0] (n=1788) |
| moveto |  61.8% [ 48.7,  74.4] (n=740) | 100.0% [100.0, 100.0] (n=1788) |
| own |  73.6% [ 63.3,  83.0] (n=740) |  99.9% [ 99.8, 100.0] (n=1788) |
| text |  97.8% [ 95.5,  99.5] (n=740) |  99.7% [ 99.4,  99.9] (n=1788) |
| fitline |  87.6% [ 83.3,  91.4] (n=740) |  99.4% [ 98.8,  99.8] (n=1788) |
| none |   0.0% [  0.0,   0.0] (n=740) | 100.0% [100.0, 100.0] (n=1788) |
| shufrep0 |  68.8% [ 64.3,  72.8] (n=740) |  88.1% [ 85.0,  90.9] (n=1788) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  98.4% [ 96.6,  99.8] (n=562) |  95.5% [ 90.2,  98.4] (n=178) |
| moveto |  50.9% [ 35.0,  66.5] (n=562) |  96.1% [ 91.2,  98.6] (n=178) |
| own |  67.4% [ 54.1,  79.6] (n=562) |  93.3% [ 85.6,  97.2] (n=178) |
| text |  97.2% [ 94.0,  99.2] (n=562) | 100.0% [100.0, 100.0] (n=178) |
| fitline |  90.0% [ 85.6,  94.4] (n=562) |  79.8% [ 62.5,  88.9] (n=178) |
| none |   0.0% [  0.0,   0.0] (n=562) |   0.0% [  0.0,   0.0] (n=178) |
| shufrep0 |  75.6% [ 72.1,  79.3] (n=562) |  47.2% [ 35.1,  55.8] (n=178) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  99.6% [ 99.2,  99.9] |  99.0% [ 98.1,  99.7] |
| moveto |  86.3% [ 79.5,  92.2] |  91.3% [ 85.3,  96.4] |
| own |  91.3% [ 86.8,  95.6] |  93.1% [ 88.9,  96.6] |
| text |  99.8% [ 99.2, 100.0] |  98.6% [ 97.2,  99.5] |
| fitline |  96.0% [ 94.5,  97.4] |  95.9% [ 94.1,  97.4] |
| none |  67.7% [ 58.9,  75.4] |  73.8% [ 66.0,  80.8] |
| shufrep0 |  82.2% [ 78.6,  85.9] |  82.7% [ 78.7,  86.4] |

### regime

| arm | both | near_only | none |
|---|---|---|---|
| replace |  99.4% [ 99.0,  99.8] (n=1593) |  99.2% [ 98.1, 100.0] (n=722) |  98.6% [ 95.3, 100.0] (n=213) |
| moveto |  99.6% [ 99.2,  99.8] (n=1593) |  74.0% [ 61.7,  85.4] (n=722) |  58.7% [ 39.3,  79.3] (n=213) |
| own |  99.2% [ 98.7,  99.6] (n=1593) |  86.4% [ 80.0,  92.9] (n=722) |  60.1% [ 43.7,  78.6] (n=213) |
| text |  99.9% [ 99.7, 100.0] (n=1593) |  97.9% [ 95.8,  99.5] (n=722) |  98.1% [ 95.3, 100.0] (n=213) |
| fitline |  97.6% [ 96.4,  98.5] (n=1593) |  93.4% [ 90.0,  96.6] (n=722) |  93.0% [ 87.6,  97.9] (n=213) |
| none |  88.8% [ 83.7,  93.3] (n=1593) |  37.3% [ 28.2,  46.2] (n=722) |  48.8% [ 36.5,  60.7] (n=213) |
| shufrep0 |  87.3% [ 83.1,  91.3] (n=1593) |  74.2% [ 70.2,  78.4] (n=722) |  73.7% [ 69.0,  77.6] (n=213) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  72.8% [ 57.1,  87.5] (n=92) |  99.5% [ 98.9,  99.9] (n=1977) |
| moveto |  64.1% [ 47.9,  78.4] (n=92) |  86.0% [ 79.2,  91.7] (n=1977) |
| own |  69.6% [ 53.3,  83.8] (n=92) |  90.7% [ 86.1,  94.8] (n=1977) |
| text |  84.8% [ 71.0,  94.8] (n=92) |  99.1% [ 98.2,  99.7] (n=1977) |
| fitline |   6.5% [  0.0,  14.8] (n=92) |  97.0% [ 95.2,  98.5] (n=1977) |
| none |   0.0% [  0.0,   0.0] (n=92) |  71.6% [ 60.6,  80.8] (n=1977) |
| shufrep0 |  19.6% [ 15.3,  23.5] (n=92) |  87.6% [ 84.7,  90.4] (n=1977) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 0.1% |  99.2% [ 98.8,  99.6] |
| moveto | 0.1% |  88.7% [ 83.6,  93.0] |
| own | 0.3% |  92.2% [ 88.8,  95.3] |
| text | 0.2% |  99.1% [ 98.4,  99.6] |
| fitline | 0.3% |  95.8% [ 94.3,  97.0] |
| none | 0.0% |  70.7% [ 63.8,  77.2] |
| shufrep0 | 0.2% |  82.4% [ 79.3,  85.7] |
