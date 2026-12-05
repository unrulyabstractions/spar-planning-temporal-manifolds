# Report card: main_20261204, experiment m1, layer 20

118 high-return prompts (59 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs. Robustness card: 15 pairs left out (v012, v021, v027, v046, v048, v049, v059, v068, v072, v077, v079, v080, v087, v093, v097).

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 88.6% (l >= 0.1, n=44) vs 11.4% (l <= -0.1, n=44): gap 77.3 points | >= 50 points | pass |
| G2 readout = choice | replace 298/300 agree (99.3%), 300/300 parsed (100.0%); text 298/300 agree (99.3%), 300/300 parsed (100.0%); unsteered 59/60 agree (98.3%), 60/60 parsed (100.0%); 60 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 donor patch (L13) | follows the donor on 100.0% (n=93 prompts where donor and prompt read differently) | >= 80% | pass |
| G4 fitting data | 464 centroid prompts from `../prompt_bank/data/t0_s0`; 7 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  90.3% [ 86.2,  93.8] (n=2500) |  96.2% [ 95.1,  97.3] | +11.89 [+10.10, +13.78] |
| moveto | 25 |  89.7% [ 85.5,  93.3] (n=2500) |  95.6% [ 94.1,  96.9] | +11.70 [+9.88, +13.62] |
| none | 25 |  51.5% [ 46.6,  56.1] (n=2500) |  57.1% [ 51.2,  62.8] | - |
| own | 25 |  90.4% [ 86.4,  93.7] (n=2500) |  96.4% [ 95.2,  97.4] | +11.90 [+10.12, +13.74] |
| text | 25 |  92.1% [ 88.1,  95.3] (n=2500) | - | +12.81 [+11.11, +14.56] |
| lineto_m | 25 |  82.8% [ 78.3,  86.8] (n=2500) |  88.2% [ 85.4,  90.8] | +9.19 [+6.98, +11.46] |
| fitline | 25 |  83.5% [ 79.6,  87.0] (n=2500) |  88.6% [ 86.6,  90.6] | +9.40 [+7.62, +11.25] |
| lineto | 25 |  67.4% [ 64.0,  70.4] (n=2500) |  73.2% [ 70.3,  76.1] | +4.74 [+3.19, +6.44] |
| sub1 | 25 |  71.6% [ 68.0,  74.8] (n=2500) |  77.0% [ 74.0,  79.9] | +5.79 [+4.06, +7.64] |
| sub4 | 25 |  80.2% [ 76.2,  83.7] (n=2500) |  86.4% [ 84.1,  88.4] | +8.81 [+6.97, +10.75] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +38.8 [+33.1, +44.6] | +39.6 [+33.8, +45.4] |
| replace - own | 25 |  -0.0 [ -0.4,  +0.3] |  +0.2 [ -0.1,  +0.6] |
| replace - text | 25 |  -1.8 [ -3.2,  -0.4] |  -1.8 [ -3.2,  -0.5] |
| replace - lineto_m | 25 |  +7.6 [ +4.8, +10.4] |  +7.4 [ +4.5, +10.3] |
| replace - fitline | 25 |  +6.8 [ +4.8,  +8.9] |  +6.8 [ +4.7,  +9.0] |
| replace - lineto | 25 | +23.0 [+20.3, +25.5] | +23.5 [+20.8, +26.0] |
| replace - sub1 | 25 | +18.7 [+16.0, +21.5] | +19.0 [+16.2, +22.0] |
| replace - sub4 | 25 | +10.1 [ +8.3, +12.1] | +10.3 [ +8.5, +12.1] |
| replace: recovered share of the per-prompt patch | 25 | +1.00 [+0.99, +1.01] | - |
| moveto - none | 25 | +38.2 [+32.3, +44.2] | +38.8 [+33.0, +44.8] |
| moveto - own | 25 |  -0.6 [ -1.3,  -0.1] |  -0.5 [ -1.2,  +0.0] |
| moveto - text | 25 |  -2.4 [ -4.1,  -0.8] |  -2.6 [ -4.3,  -1.0] |
| moveto - lineto_m | 25 |  +7.0 [ +4.1,  +9.8] |  +6.7 [ +3.9,  +9.6] |
| moveto - fitline | 25 |  +6.2 [ +4.1,  +8.4] |  +6.0 [ +3.8,  +8.4] |
| moveto - lineto | 25 | +22.4 [+19.6, +25.0] | +22.8 [+20.0, +25.3] |
| moveto - sub1 | 25 | +18.1 [+15.4, +20.9] | +18.3 [+15.4, +21.2] |
| moveto - sub4 | 25 |  +9.5 [ +7.7, +11.4] |  +9.5 [ +7.8, +11.3] |
| moveto: recovered share of the per-prompt patch | 25 | +0.98 [+0.96, +1.00] | - |
| replace - text: (a) low-return far share | 25 |  +0.5 [ -1.8,  +3.2] |  +0.0 [ -1.4,  +1.4] |
| replace - text: (b) same-side pairs keeping their side | 25 |  -0.9 [ -2.0,  -0.2] |  -0.7 [ -1.7,  +0.1] |
| moveto - text: (a) low-return far share | 25 |  +0.5 [ +0.0,  +1.6] |  +0.5 [ +0.0,  +1.6] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  -1.2 [ -2.6,  -0.2] |  -1.0 [ -2.5,  +0.0] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs random (size-matched) | 19 | 90.3% | 54.8% | 52.1% | 0.05 (0.05) | 89.8%, 54.1%, 0.05 |
| moveto vs random (size-matched) | 19 | 89.7% | 54.8% | 52.1% | 0.05 (0.05) | 89.1%, 54.1%, 0.05 |
| replace vs shuffled curve | 19 | 90.3% | 63.9% | 55.6% | 0.05 (0.05) | 89.8%, 63.2%, 0.05 |
| moveto vs shuffled curve | 19 | 89.7% | 63.9% | 55.6% | 0.05 (0.05) | 89.1%, 63.2%, 0.05 |
| replace vs random (replace-sized) | 19 | 90.3% | 54.9% | 52.1% | 0.05 (0.05) | 89.8%, 53.5%, 0.05 |
| moveto vs random (replace-sized) | 19 | 89.7% | 54.9% | 52.1% | 0.05 (0.05) | 89.1%, 53.5%, 0.05 |
| replace vs shuffled curve (replace form) | 19 | 90.3% | 68.7% | 56.6% | 0.05 (0.05) | 89.8%, 68.3%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 89.7% | 68.7% | 56.6% | 0.05 (0.05) | 89.1%, 68.3%, 0.05 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  88.5% [ 82.7,  93.6] (n=1090) |  91.7% [ 84.2,  97.5] (n=1158) |
| moveto |  88.3% [ 82.4,  93.5] (n=1090) |  91.5% [ 84.1,  97.2] (n=1158) |
| own |  88.5% [ 82.5,  93.6] (n=1090) |  91.9% [ 84.8,  97.5] (n=1158) |
| text |  90.2% [ 84.3,  95.2] (n=1090) |  92.7% [ 85.5,  98.2] (n=1158) |
| lineto_m |  75.9% [ 66.6,  83.8] (n=1090) |  91.7% [ 84.3,  97.5] (n=1158) |
| fitline |  74.5% [ 67.3,  80.8] (n=1090) |  92.6% [ 85.3,  98.3] (n=1158) |
| none |  11.9% [  5.3,  20.0] (n=1090) |  85.6% [ 76.8,  93.7] (n=1158) |
| randto0 |   7.3% [  2.7,  13.2] (n=1090) |  93.9% [ 88.7,  98.3] (n=1158) |
| shufto0 |  43.7% [ 35.0,  52.8] (n=1090) |  82.2% [ 74.9,  87.9] (n=1158) |
| randrep0 |   8.9% [  3.9,  15.2] (n=1090) |  93.4% [ 87.6,  98.4] (n=1158) |
| shufrep0 |  63.2% [ 56.9,  69.0] (n=1090) |  72.4% [ 65.3,  78.2] (n=1158) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  85.8% [ 75.9,  93.8] (n=626) |  92.2% [ 87.5,  96.2] (n=464) |
| moveto |  85.5% [ 75.5,  93.7] (n=626) |  92.2% [ 87.7,  96.1] (n=464) |
| own |  85.3% [ 75.3,  93.5] (n=626) |  92.9% [ 88.6,  96.4] (n=464) |
| text |  83.7% [ 73.6,  92.1] (n=626) |  98.9% [ 97.5,  99.8] (n=464) |
| lineto_m |  81.8% [ 71.2,  90.6] (n=626) |  67.9% [ 49.7,  81.7] (n=464) |
| fitline |  79.2% [ 69.7,  87.6] (n=626) |  68.1% [ 55.1,  78.0] (n=464) |
| none |  10.5% [  2.7,  21.6] (n=626) |  13.8% [  3.3,  27.0] (n=464) |
| randto0 |  10.5% [  3.2,  20.4] (n=626) |   3.0% [  0.0,   7.8] (n=464) |
| shufto0 |  42.7% [ 30.8,  54.2] (n=626) |  45.0% [ 30.2,  57.9] (n=464) |
| randrep0 |  12.1% [  3.9,  22.9] (n=626) |   4.5% [  0.0,  10.8] (n=464) |
| shufrep0 |  62.8% [ 54.0,  70.1] (n=626) |  63.8% [ 52.8,  72.5] (n=464) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  91.7% [ 87.1,  95.4] |  89.0% [ 84.3,  93.0] |
| moveto |  90.8% [ 86.3,  94.6] |  88.6% [ 83.9,  92.8] |
| own |  91.5% [ 87.2,  95.1] |  89.2% [ 84.6,  93.2] |
| text |  93.5% [ 89.0,  97.2] |  90.6% [ 86.2,  94.5] |
| lineto_m |  83.3% [ 78.3,  87.9] |  82.2% [ 77.4,  86.7] |
| fitline |  84.8% [ 80.5,  88.8] |  82.2% [ 77.8,  86.3] |
| none |  50.9% [ 45.7,  56.0] |  52.2% [ 47.0,  57.2] |
| randto0 |  53.8% [ 48.3,  59.1] |  52.0% [ 46.9,  57.4] |
| shufto0 |  64.4% [ 60.4,  68.1] |  63.4% [ 59.3,  67.2] |
| randrep0 |  54.1% [ 48.6,  59.5] |  52.9% [ 47.5,  58.7] |
| shufrep0 |  68.5% [ 65.4,  71.5] |  67.6% [ 64.5,  70.5] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  88.7% [ 82.3,  93.9] (n=1306) |  92.0% [ 87.2,  96.3] (n=1194) |
| moveto |  88.0% [ 81.6,  93.3] (n=1306) |  91.6% [ 86.5,  96.0] (n=1194) |
| own |  89.4% [ 83.2,  94.3] (n=1306) |  91.5% [ 86.5,  95.8] (n=1194) |
| text |  93.1% [ 86.8,  98.1] (n=1306) |  91.0% [ 86.3,  95.2] (n=1194) |
| lineto_m |  77.7% [ 71.0,  83.6] (n=1306) |  88.3% [ 83.2,  93.0] (n=1194) |
| fitline |  79.1% [ 73.4,  84.0] (n=1306) |  88.4% [ 83.5,  92.5] (n=1194) |
| none |  57.6% [ 50.7,  64.3] (n=1306) |  44.9% [ 38.8,  50.6] (n=1194) |
| randto0 |  56.4% [ 49.1,  63.6] (n=1306) |  49.1% [ 42.4,  56.0] (n=1194) |
| shufto0 |  65.8% [ 61.0,  70.3] (n=1306) |  61.8% [ 55.1,  67.6] (n=1194) |
| randrep0 |  57.1% [ 49.7,  64.3] (n=1306) |  49.5% [ 42.8,  56.9] (n=1194) |
| shufrep0 |  68.5% [ 64.1,  72.4] (n=1306) |  67.6% [ 64.0,  71.1] (n=1194) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |   5.8% [  0.0,  13.2] (n=208) |  86.8% [ 78.8,  93.0] (n=1404) |
| moveto |   5.8% [  0.6,  12.6] (n=208) |  86.6% [ 78.6,  92.9] (n=1404) |
| own |   5.8% [  0.5,  12.8] (n=208) |  87.0% [ 79.2,  93.1] (n=1404) |
| text |   5.3% [  0.5,  12.2] (n=208) |  86.7% [ 79.0,  92.7] (n=1404) |
| lineto_m |   3.4% [  0.0,   8.8] (n=208) |  85.3% [ 77.3,  91.6] (n=1404) |
| fitline |   2.9% [  0.0,   7.7] (n=208) |  84.5% [ 76.7,  90.7] (n=1404) |
| none |   1.9% [  0.0,   6.6] (n=208) |  52.7% [ 39.8,  65.2] (n=1404) |
| randto0 |   5.8% [  0.0,  14.0] (n=208) |  56.1% [ 43.7,  68.6] (n=1404) |
| shufto0 |   2.4% [  0.0,   6.2] (n=208) |  64.0% [ 54.6,  72.2] (n=1404) |
| randrep0 |   6.7% [  0.0,  15.2] (n=208) |  57.1% [ 44.5,  69.7] (n=1404) |
| shufrep0 |   2.4% [  0.0,   5.4] (n=208) |  68.7% [ 62.0,  74.5] (n=1404) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 0.9% |  89.8% [ 85.7,  93.4] |
| moveto | 1.2% |  89.1% [ 84.7,  92.8] |
| own | 1.3% |  89.6% [ 85.4,  93.1] |
| text | 0.7% |  91.6% [ 87.5,  95.0] |
| lineto_m | 0.8% |  82.4% [ 77.8,  86.6] |
| fitline | 0.8% |  83.1% [ 79.1,  86.7] |
| none | 2.6% |  50.2% [ 45.1,  55.2] |
| randto0 | 1.8% |  52.0% [ 47.0,  56.7] |
| shufto0 | 1.1% |  63.2% [ 59.4,  66.8] |
| randrep0 | 2.3% |  52.2% [ 47.2,  57.2] |
| shufrep0 | 1.0% |  67.6% [ 64.7,  70.4] |
