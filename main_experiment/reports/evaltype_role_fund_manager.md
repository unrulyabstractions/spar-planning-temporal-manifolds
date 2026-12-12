# Report card: role_fund_manager, experiment m1, layer 20

108 high-return prompts (80 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 71.4% (l >= 0.1, n=70) vs 0.0% (l <= -0.1, n=38): gap 71.4 points | >= 50 points | pass |
| G2 readout = choice | replace 301/305 agree (98.7%), 305/305 parsed (100.0%); text 301/305 agree (98.7%), 305/305 parsed (100.0%); unsteered 60/61 agree (98.4%), 61/61 parsed (100.0%); 61 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 | not found in the run's files | | MISSING |
| G4 fitting data | 470 centroid prompts from `../prompt_bank/data/t0_s0`; 1 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  78.5% [ 72.5,  84.0] (n=2399) |  92.1% [ 89.5,  94.4] | +5.34 [+3.86, +7.02] |
| moveto | 25 |  69.3% [ 62.7,  75.8] (n=2399) |  84.7% [ 79.2,  89.2] | +2.95 [+1.94, +3.99] |
| none | 25 |  59.8% [ 52.8,  66.6] (n=2399) |  75.1% [ 67.8,  81.3] | - |
| own | 25 |  73.5% [ 67.4,  79.2] (n=2399) |  88.4% [ 84.6,  91.7] | +4.06 [+2.72, +5.51] |
| text | 25 |  77.9% [ 72.3,  83.3] (n=2399) | - | +4.60 [+3.26, +6.20] |
| lineto_m | 25 |  66.7% [ 60.5,  72.8] (n=2399) |  82.0% [ 76.9,  86.5] | +2.28 [+1.34, +3.26] |
| fitline | 25 |  75.7% [ 69.2,  81.6] (n=2399) |  89.5% [ 86.5,  92.3] | +4.32 [+2.87, +5.98] |
| lineto | 25 |  61.3% [ 54.5,  68.0] (n=2399) |  76.0% [ 69.9,  81.5] | +0.91 [+0.22, +1.64] |
| sub1 | 25 |  61.9% [ 54.9,  68.6] (n=2399) |  76.2% [ 69.7,  81.8] | +1.11 [+0.43, +1.82] |
| sub4 | 25 |  66.7% [ 60.1,  73.0] (n=2399) |  81.8% [ 75.7,  86.8] | +2.41 [+1.60, +3.24] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +18.8 [+12.4, +26.0] | +18.9 [+12.5, +26.1] |
| replace - own | 25 |  +5.0 [ +2.5,  +8.0] |  +4.9 [ +2.4,  +7.8] |
| replace - text | 25 |  +0.7 [ -1.7,  +3.1] |  +1.0 [ -1.3,  +3.3] |
| replace - lineto_m | 25 | +11.8 [ +8.0, +16.3] | +11.8 [ +7.9, +16.2] |
| replace - fitline | 25 |  +2.9 [ +1.3,  +4.6] |  +3.1 [ +1.5,  +4.8] |
| replace - lineto | 25 | +17.3 [+12.1, +23.0] | +17.0 [+11.8, +22.9] |
| replace - sub1 | 25 | +16.7 [+11.5, +22.8] | +16.7 [+11.4, +22.8] |
| replace - sub4 | 25 | +11.8 [ +7.1, +17.4] | +11.5 [ +6.8, +17.1] |
| replace: recovered share of the per-prompt patch | 25 | +1.36 [+1.17, +1.73] | - |
| moveto - none | 25 |  +9.5 [ +5.2, +14.0] |  +9.8 [ +5.6, +14.4] |
| moveto - own | 25 |  -4.3 [ -8.7,  -0.9] |  -4.2 [ -8.6,  -0.8] |
| moveto - text | 25 |  -8.6 [-13.8,  -3.9] |  -8.1 [-13.3,  -3.6] |
| moveto - lineto_m | 25 |  +2.6 [ +0.1,  +4.9] |  +2.7 [ +0.3,  +5.0] |
| moveto - fitline | 25 |  -6.4 [-11.8,  -1.7] |  -6.0 [-11.5,  -1.2] |
| moveto - lineto | 25 |  +8.0 [ +4.6, +11.6] |  +8.0 [ +4.6, +11.5] |
| moveto - sub1 | 25 |  +7.4 [ +4.3, +10.9] |  +7.6 [ +4.5, +11.1] |
| moveto - sub4 | 25 |  +2.5 [ +0.6,  +5.1] |  +2.5 [ +0.5,  +5.0] |
| moveto: recovered share of the per-prompt patch | 25 | +0.69 [+0.48, +0.91] | - |
| replace - text: (a) low-return far share | 25 |  -0.9 [ -3.1,  +0.0] |  -0.4 [ -1.5,  +0.0] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +0.5 [ -2.4,  +3.5] |  +0.6 [ -2.1,  +3.3] |
| moveto - text: (a) low-return far share | 25 |  -0.9 [ -3.1,  +0.0] |  -0.4 [ -1.5,  +0.0] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  -1.8 [ -4.8,  +1.2] |  -1.5 [ -4.4,  +1.3] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs random (size-matched) | 19 | 78.5% | 62.7% | 61.6% | 0.05 (0.05) | 77.9%, 62.3%, 0.05 |
| moveto vs random (size-matched) | 19 | 69.3% | 62.7% | 61.6% | 0.05 (0.05) | 68.8%, 62.3%, 0.05 |
| replace vs shuffled curve | 19 | 78.5% | 63.2% | 59.7% | 0.05 (0.05) | 77.9%, 62.6%, 0.05 |
| moveto vs shuffled curve | 19 | 69.3% | 63.2% | 59.7% | 0.05 (0.05) | 68.8%, 62.6%, 0.05 |
| replace vs random (replace-sized) | 19 | 78.5% | 64.6% | 63.0% | 0.05 (0.05) | 77.9%, 63.7%, 0.05 |
| moveto vs random (replace-sized) | 19 | 69.3% | 64.6% | 63.0% | 0.05 (0.05) | 68.8%, 63.7%, 0.05 |
| replace vs shuffled curve (replace form) | 19 | 78.5% | 71.5% | 66.4% | 0.05 (0.05) | 77.9%, 70.8%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 69.3% | 71.5% | 66.4% | 0.20 (0.05) | 68.8%, 70.8%, 0.20 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  69.0% [ 57.1,  80.7] (n=861) |  83.9% [ 75.6,  90.6] (n=1538) |
| moveto |  47.3% [ 35.6,  59.4] (n=861) |  81.6% [ 72.9,  89.1] (n=1538) |
| own |  56.7% [ 44.3,  68.8] (n=861) |  83.0% [ 74.7,  89.8] (n=1538) |
| text |  68.1% [ 55.8,  80.5] (n=861) |  83.4% [ 75.8,  89.7] (n=1538) |
| lineto_m |  38.6% [ 27.5,  49.4] (n=861) |  82.4% [ 74.4,  89.1] (n=1538) |
| fitline |  61.1% [ 48.9,  72.9] (n=861) |  83.8% [ 74.9,  91.0] (n=1538) |
| none |  18.8% [ 10.2,  30.0] (n=861) |  82.7% [ 73.6,  90.3] (n=1538) |
| randto0 |   7.8% [  2.0,  14.5] (n=861) |  93.4% [ 88.3,  97.1] (n=1538) |
| shufto0 |  28.5% [ 19.4,  38.5] (n=861) |  79.3% [ 70.6,  86.4] (n=1538) |
| randrep0 |   8.6% [  2.5,  15.7] (n=861) |  95.4% [ 91.5,  98.3] (n=1538) |
| shufrep0 |  51.3% [ 40.0,  62.6] (n=861) |  75.8% [ 67.2,  82.8] (n=1538) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  54.7% [ 37.6,  70.8] (n=561) |  95.7% [ 91.5,  98.4] (n=300) |
| moveto |  22.8% [ 11.6,  35.2] (n=561) |  93.0% [ 88.0,  96.7] (n=300) |
| own |  37.8% [ 21.4,  53.8] (n=561) |  92.0% [ 86.0,  96.6] (n=300) |
| text |  52.6% [ 35.0,  69.3] (n=561) |  97.0% [ 94.7,  98.8] (n=300) |
| lineto_m |  23.0% [ 11.6,  34.5] (n=561) |  67.7% [ 50.4,  80.4] (n=300) |
| fitline |  51.9% [ 34.5,  68.2] (n=561) |  78.3% [ 65.0,  88.2] (n=300) |
| none |   0.0% [  0.0,   0.0] (n=561) |  54.0% [ 36.7,  70.3] (n=300) |
| randto0 |   3.7% [  0.0,  10.8] (n=561) |  15.3% [  4.1,  29.5] (n=300) |
| shufto0 |  13.9% [  5.1,  22.3] (n=561) |  55.7% [ 39.4,  70.4] (n=300) |
| randrep0 |   4.3% [  0.0,  12.4] (n=561) |  16.7% [  6.0,  30.1] (n=300) |
| shufrep0 |  44.9% [ 28.6,  61.2] (n=561) |  63.3% [ 52.8,  73.1] (n=300) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  81.0% [ 73.4,  87.7] |  76.2% [ 69.2,  83.0] |
| moveto |  74.3% [ 65.9,  82.2] |  64.5% [ 56.5,  73.0] |
| own |  75.3% [ 67.2,  82.9] |  71.9% [ 64.5,  78.8] |
| text |  79.5% [ 71.8,  86.3] |  76.3% [ 69.8,  82.5] |
| lineto_m |  71.7% [ 63.0,  79.6] |  61.9% [ 54.0,  69.8] |
| fitline |  77.5% [ 69.8,  84.3] |  73.9% [ 66.3,  81.1] |
| none |  60.4% [ 52.2,  68.0] |  59.1% [ 50.3,  67.3] |
| randto0 |  62.5% [ 54.5,  69.9] |  62.8% [ 54.2,  71.2] |
| shufto0 |  64.1% [ 56.9,  70.8] |  58.2% [ 49.7,  66.6] |
| randrep0 |  63.7% [ 55.8,  70.9] |  64.8% [ 56.3,  73.1] |
| shufrep0 |  66.9% [ 60.1,  73.1] |  67.1% [ 59.8,  74.3] |

### regime

| arm | both | near_only | none |
|---|---|---|---|
| replace |  83.6% [ 76.0,  89.9] (n=1571) |  65.9% [ 54.5,  77.8] (n=569) |  75.7% [ 58.9,  90.7] (n=259) |
| moveto |  80.6% [ 72.9,  87.5] (n=1571) |  52.7% [ 41.1,  64.6] (n=569) |  36.7% [ 25.2,  48.1] (n=259) |
| own |  81.8% [ 74.5,  88.2] (n=1571) |  62.6% [ 52.1,  73.9] (n=569) |  47.5% [ 33.3,  63.1] (n=259) |
| text |  84.2% [ 77.3,  90.0] (n=1571) |  60.1% [ 49.5,  72.2] (n=569) |  78.8% [ 62.2,  93.0] (n=259) |
| lineto_m |  77.3% [ 69.5,  84.7] (n=1571) |  50.8% [ 42.3,  59.5] (n=569) |  37.1% [ 25.5,  48.4] (n=259) |
| fitline |  80.3% [ 71.7,  87.4] (n=1571) |  64.3% [ 53.5,  76.4] (n=569) |  72.6% [ 56.4,  87.4] (n=259) |
| none |  74.3% [ 66.5,  81.6] (n=1571) |  32.0% [ 22.1,  39.9] (n=569) |  32.8% [ 22.7,  42.4] (n=259) |
| randto0 |  77.3% [ 69.8,  83.8] (n=1571) |  35.7% [ 28.1,  41.7] (n=569) |  32.8% [ 22.7,  42.4] (n=259) |
| shufto0 |  73.0% [ 65.2,  80.5] (n=1571) |  40.9% [ 32.0,  48.5] (n=569) |  32.8% [ 22.7,  42.4] (n=259) |
| randrep0 |  79.6% [ 73.2,  85.3] (n=1571) |  36.2% [ 28.6,  42.3] (n=569) |  32.8% [ 22.7,  42.4] (n=259) |
| shufrep0 |  73.3% [ 65.8,  80.3] (n=1571) |  52.7% [ 42.5,  65.7] (n=569) |  60.6% [ 49.1,  73.1] (n=259) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |   0.0% [  0.0,   0.0] (n=228) |  72.8% [ 63.5,  80.4] (n=1832) |
| moveto |   0.0% [  0.0,   0.0] (n=228) |  60.9% [ 50.5,  69.9] (n=1832) |
| own |   0.0% [  0.0,   0.0] (n=228) |  66.6% [ 56.6,  74.9] (n=1832) |
| text |   0.9% [  0.0,   3.1] (n=228) |  72.4% [ 63.4,  80.2] (n=1832) |
| lineto_m |   0.0% [  0.0,   0.0] (n=228) |  62.3% [ 52.3,  70.9] (n=1832) |
| fitline |   0.0% [  0.0,   0.0] (n=228) |  71.9% [ 62.2,  80.2] (n=1832) |
| none |   0.0% [  0.0,   0.0] (n=228) |  54.9% [ 43.2,  65.0] (n=1832) |
| randto0 |   0.0% [  0.0,   0.0] (n=228) |  65.0% [ 54.0,  74.0] (n=1832) |
| shufto0 |   0.0% [  0.0,   0.0] (n=228) |  57.8% [ 47.4,  66.8] (n=1832) |
| randrep0 |   0.0% [  0.0,   0.0] (n=228) |  66.9% [ 56.1,  75.7] (n=1832) |
| shufrep0 |   0.0% [  0.0,   0.0] (n=228) |  66.2% [ 56.4,  74.0] (n=1832) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 1.8% |  77.9% [ 71.8,  83.3] |
| moveto | 0.8% |  68.8% [ 62.2,  75.3] |
| own | 1.8% |  72.9% [ 66.7,  78.7] |
| text | 2.2% |  76.9% [ 71.2,  82.6] |
| lineto_m | 0.8% |  66.1% [ 59.7,  72.3] |
| fitline | 1.9% |  74.8% [ 68.2,  80.9] |
| none | 1.8% |  58.9% [ 51.8,  65.9] |
| randto0 | 1.2% |  62.3% [ 55.6,  68.9] |
| shufto0 | 1.0% |  60.5% [ 54.0,  66.8] |
| randrep0 | 1.3% |  63.7% [ 57.1,  70.0] |
| shufrep0 | 1.8% |  66.3% [ 60.1,  72.1] |
