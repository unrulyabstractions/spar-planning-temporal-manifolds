# Report card: main, experiment m1, layer 12

118 high-return prompts (59 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs. Robustness card: 15 pairs left out (v012, v021, v027, v046, v048, v049, v059, v068, v072, v077, v079, v080, v087, v093, v097).

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 84.1% (l >= 0.1, n=44) vs 9.1% (l <= -0.1, n=44): gap 75.0 points | >= 50 points | pass |
| G2 readout = choice | replace 298/300 agree (99.3%), 300/300 parsed (100.0%); text 296/300 agree (98.7%), 300/300 parsed (100.0%); unsteered 60/60 agree (100.0%), 60/60 parsed (100.0%); 60 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 donor patch (L6) | follows the donor on 97.9% (n=94 prompts where donor and prompt read differently) | >= 80% | pass |
| G4 fitting data | 464 centroid prompts from `../prompt_bank/data/t0_s0`; 7 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  93.4% [ 90.7,  95.8] (n=2500) |  97.0% [ 95.8,  98.0] | +3.27 [+2.91, +3.67] |
| moveto | 25 |  88.9% [ 85.7,  91.7] (n=2500) |  93.3% [ 91.3,  95.2] | +2.77 [+2.38, +3.23] |
| none | 25 |  55.5% [ 51.0,  59.9] (n=2500) |  60.0% [ 55.1,  64.9] | - |
| own | 25 |  92.5% [ 89.8,  94.9] (n=2500) |  96.9% [ 95.5,  98.1] | +3.20 [+2.84, +3.62] |
| text | 25 |  94.2% [ 91.9,  96.3] (n=2500) | - | +3.70 [+3.34, +4.12] |
| lineto_m | 25 |  88.1% [ 85.6,  90.4] (n=2500) |  92.3% [ 90.2,  94.2] | +2.74 [+2.32, +3.23] |
| fitline | 25 |  91.5% [ 88.8,  94.0] (n=2500) |  95.7% [ 94.4,  96.8] | +2.91 [+2.57, +3.32] |
| lineto | 25 |  83.0% [ 80.0,  86.1] (n=2500) |  87.1% [ 84.5,  89.7] | +2.21 [+1.81, +2.69] |
| sub1 | 25 |  84.2% [ 81.5,  86.9] (n=2500) |  88.5% [ 86.1,  90.8] | +2.23 [+1.85, +2.68] |
| sub4 | 25 |  88.3% [ 85.3,  90.9] (n=2500) |  92.3% [ 90.4,  94.1] | +2.66 [+2.28, +3.10] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +37.9 [+32.9, +42.9] | +41.7 [+35.3, +48.5] |
| replace - own | 25 |  +0.9 [ +0.1,  +1.7] |  +1.5 [ +0.1,  +2.9] |
| replace - text | 25 |  -0.8 [ -2.1,  +0.4] |  +1.2 [ -0.5,  +2.9] |
| replace - lineto_m | 25 |  +5.3 [ +3.5,  +7.2] |  +5.3 [ +2.6,  +7.9] |
| replace - fitline | 25 |  +1.8 [ +1.1,  +2.6] |  +3.9 [ +2.7,  +5.2] |
| replace - lineto | 25 | +10.3 [ +8.0, +12.6] | +12.2 [ +9.2, +15.1] |
| replace - sub1 | 25 |  +9.1 [ +7.1, +11.2] | +12.1 [ +9.2, +14.9] |
| replace - sub4 | 25 |  +5.1 [ +3.6,  +6.5] |  +7.2 [ +4.9,  +9.3] |
| replace: recovered share of the per-prompt patch | 25 | +1.02 [+1.00, +1.05] | - |
| moveto - none | 25 | +33.4 [+27.9, +39.2] | +36.6 [+29.6, +44.1] |
| moveto - own | 25 |  -3.6 [ -5.1,  -2.1] |  -3.6 [ -6.2,  -0.9] |
| moveto - text | 25 |  -5.2 [ -7.4,  -3.3] |  -4.0 [ -7.0,  -0.8] |
| moveto - lineto_m | 25 |  +0.8 [ -0.8,  +2.5] |  +0.2 [ -1.4,  +1.8] |
| moveto - fitline | 25 |  -2.6 [ -4.2,  -1.1] |  -1.2 [ -3.5,  +1.2] |
| moveto - lineto | 25 |  +5.9 [ +4.3,  +7.5] |  +7.1 [ +5.2,  +9.0] |
| moveto - sub1 | 25 |  +4.7 [ +3.0,  +6.4] |  +7.0 [ +4.9,  +9.0] |
| moveto - sub4 | 25 |  +0.6 [ -0.3,  +1.7] |  +2.0 [ +0.7,  +3.4] |
| moveto: recovered share of the per-prompt patch | 25 | +0.90 [+0.85, +0.94] | - |
| replace - text: (a) low-return far share | 25 |  -0.5 [ -5.9,  +5.2] |  -3.4 [ -7.1,  +0.6] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +0.7 [ -0.5,  +2.0] |  +2.1 [ +0.7,  +3.9] |
| moveto - text: (a) low-return far share | 25 |  -2.9 [ -8.1,  +1.6] |  -2.9 [ -8.2,  +2.1] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  -0.3 [ -1.6,  +0.8] |  +0.8 [ -0.8,  +2.7] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs random (size-matched) | 19 | 93.4% | 61.7% | 57.2% | 0.05 (0.05) | 84.1%, 44.7%, 0.05 |
| moveto vs random (size-matched) | 19 | 88.9% | 61.7% | 57.2% | 0.05 (0.05) | 79.0%, 44.7%, 0.05 |
| replace vs shuffled curve | 19 | 93.4% | 65.6% | 57.4% | 0.05 (0.05) | 84.1%, 54.3%, 0.05 |
| moveto vs shuffled curve | 19 | 88.9% | 65.6% | 57.4% | 0.05 (0.05) | 79.0%, 54.3%, 0.05 |
| replace vs random (replace-sized) | 19 | 93.4% | 62.5% | 56.8% | 0.05 (0.05) | 84.1%, 46.2%, 0.05 |
| moveto vs random (replace-sized) | 19 | 88.9% | 62.5% | 56.8% | 0.05 (0.05) | 79.0%, 46.2%, 0.05 |
| replace vs shuffled curve (replace form) | 19 | 93.4% | 71.2% | 59.8% | 0.05 (0.05) | 84.1%, 62.2%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 88.9% | 71.2% | 59.8% | 0.05 (0.05) | 79.0%, 62.2%, 0.05 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  90.9% [ 85.6,  95.4] (n=1090) |  95.0% [ 90.8,  98.1] (n=1158) |
| moveto |  83.3% [ 76.4,  89.3] (n=1090) |  94.0% [ 89.7,  97.1] (n=1158) |
| own |  89.6% [ 83.9,  94.4] (n=1090) |  94.6% [ 90.8,  97.5] (n=1158) |
| text |  93.1% [ 88.2,  97.1] (n=1090) |  94.3% [ 90.5,  97.2] (n=1158) |
| lineto_m |  82.7% [ 75.3,  88.6] (n=1090) |  93.3% [ 89.2,  96.3] (n=1158) |
| fitline |  88.3% [ 83.0,  92.6] (n=1090) |  94.0% [ 89.8,  97.1] (n=1158) |
| none |  15.4% [  8.7,  22.4] (n=1090) |  90.8% [ 85.2,  95.5] (n=1158) |
| randto0 |  13.1% [  6.8,  19.8] (n=1090) |  88.3% [ 82.2,  93.1] (n=1158) |
| shufto0 |  42.6% [ 35.1,  49.6] (n=1090) |  79.8% [ 73.5,  84.9] (n=1158) |
| randrep0 |  13.4% [  7.1,  20.2] (n=1090) |  87.6% [ 81.3,  92.6] (n=1158) |
| shufrep0 |  63.6% [ 57.8,  68.4] (n=1090) |  71.2% [ 65.4,  75.7] (n=1158) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  87.5% [ 78.4,  94.8] (n=626) |  95.5% [ 92.7,  97.9] (n=464) |
| moveto |  86.1% [ 76.1,  93.9] (n=626) |  79.5% [ 69.4,  87.4] (n=464) |
| own |  87.1% [ 77.3,  94.8] (n=626) |  93.1% [ 88.7,  96.8] (n=464) |
| text |  88.7% [ 80.0,  95.6] (n=626) |  99.1% [ 97.7, 100.0] (n=464) |
| lineto_m |  87.7% [ 78.4,  95.2] (n=626) |  75.9% [ 62.8,  85.3] (n=464) |
| fitline |  87.7% [ 78.9,  94.7] (n=626) |  89.0% [ 84.9,  93.0] (n=464) |
| none |   9.6% [  2.5,  17.9] (n=626) |  23.3% [ 11.7,  33.5] (n=464) |
| randto0 |   5.6% [  0.5,  12.0] (n=626) |  23.3% [ 11.7,  33.5] (n=464) |
| shufto0 |  40.9% [ 31.5,  49.7] (n=626) |  44.8% [ 32.5,  55.5] (n=464) |
| randrep0 |   5.8% [  0.7,  12.1] (n=626) |  23.7% [ 12.2,  33.7] (n=464) |
| shufrep0 |  60.7% [ 51.2,  68.2] (n=626) |  67.5% [ 61.2,  72.7] (n=464) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  92.0% [ 87.7,  95.6] |  94.7% [ 92.3,  96.8] |
| moveto |  88.4% [ 84.3,  92.1] |  89.4% [ 85.8,  92.8] |
| own |  91.7% [ 87.9,  95.2] |  93.3% [ 90.2,  95.9] |
| text |  92.0% [ 88.3,  95.6] |  96.3% [ 94.1,  98.1] |
| lineto_m |  86.9% [ 82.9,  90.4] |  89.3% [ 86.4,  91.9] |
| fitline |  90.3% [ 86.1,  94.0] |  92.7% [ 90.2,  95.0] |
| none |  55.8% [ 50.7,  60.8] |  55.1% [ 50.1,  60.0] |
| randto0 |  54.6% [ 49.2,  60.1] |  50.6% [ 44.4,  56.3] |
| shufto0 |  63.1% [ 59.8,  66.1] |  61.0% [ 57.3,  64.4] |
| randrep0 |  54.1% [ 48.4,  59.7] |  50.7% [ 44.4,  56.3] |
| shufrep0 |  66.8% [ 64.3,  69.0] |  68.1% [ 66.0,  69.9] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  93.7% [ 90.2,  96.7] (n=1306) |  93.0% [ 89.0,  96.6] (n=1194) |
| moveto |  86.7% [ 82.1,  90.5] (n=1306) |  91.4% [ 87.3,  95.2] (n=1194) |
| own |  93.0% [ 89.7,  96.0] (n=1306) |  91.9% [ 87.7,  95.7] (n=1194) |
| text |  95.1% [ 92.3,  97.6] (n=1306) |  93.1% [ 89.6,  96.4] (n=1194) |
| lineto_m |  85.5% [ 82.1,  88.5] (n=1306) |  91.0% [ 87.4,  94.5] (n=1194) |
| fitline |  91.0% [ 87.1,  94.3] (n=1306) |  92.1% [ 88.4,  95.7] (n=1194) |
| none |  62.7% [ 57.4,  67.7] (n=1306) |  47.6% [ 41.2,  53.7] (n=1194) |
| randto0 |  61.8% [ 56.3,  67.1] (n=1306) |  42.6% [ 35.0,  50.2] (n=1194) |
| shufto0 |  64.4% [ 60.1,  68.2] (n=1306) |  59.5% [ 55.9,  62.8] (n=1194) |
| randrep0 |  61.3% [ 55.6,  66.8] (n=1306) |  42.7% [ 35.2,  50.2] (n=1194) |
| shufrep0 |  67.5% [ 64.7,  70.0] (n=1306) |  67.4% [ 64.6,  69.8] (n=1194) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  25.5% [ 13.6,  36.8] (n=208) |  90.2% [ 85.2,  94.7] (n=1404) |
| moveto |  23.1% [ 13.0,  32.5] (n=208) |  89.0% [ 83.5,  93.6] (n=1404) |
| own |  26.9% [ 16.7,  37.1] (n=208) |  89.9% [ 84.7,  94.3] (n=1404) |
| text |  26.0% [ 15.7,  35.9] (n=208) |  90.7% [ 86.0,  94.7] (n=1404) |
| lineto_m |  24.0% [ 13.3,  34.7] (n=208) |  89.7% [ 84.6,  94.1] (n=1404) |
| fitline |  24.0% [ 13.3,  34.7] (n=208) |  90.2% [ 85.2,  94.6] (n=1404) |
| none |  13.5% [  4.3,  23.3] (n=208) |  53.9% [ 41.6,  65.9] (n=1404) |
| randto0 |  15.4% [  5.6,  25.5] (n=208) |  51.3% [ 39.0,  63.4] (n=1404) |
| shufto0 |   8.2% [  2.2,  15.1] (n=208) |  61.5% [ 53.1,  68.9] (n=1404) |
| randrep0 |  16.3% [  6.1,  27.0] (n=208) |  50.7% [ 38.3,  62.9] (n=1404) |
| shufrep0 |   4.3% [  1.6,   7.2] (n=208) |  64.0% [ 57.7,  69.0] (n=1404) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 12.8% |  84.1% [ 80.4,  87.6] |
| moveto | 15.4% |  79.0% [ 75.0,  82.6] |
| own | 14.0% |  82.6% [ 78.5,  86.4] |
| text | 13.9% |  83.0% [ 79.1,  86.7] |
| lineto_m | 14.0% |  78.8% [ 75.2,  82.2] |
| fitline | 15.6% |  80.2% [ 76.3,  83.8] |
| none | 23.8% |  42.4% [ 36.5,  48.4] |
| randto0 | 24.9% |  40.4% [ 34.3,  46.6] |
| shufto0 | 23.1% |  49.9% [ 45.1,  54.2] |
| randrep0 | 25.4% |  40.1% [ 33.8,  46.4] |
| shufrep0 | 15.2% |  58.0% [ 55.2,  60.8] |
