# Report card: main, experiment m1, layer 12

140 high-return prompts (70 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 83.3% (l >= 0.1, n=54) vs 8.0% (l <= -0.1, n=50): gap 75.3 points | >= 50 points | pass |
| G2 readout = choice | replace 298/300 agree (99.3%), 300/300 parsed (100.0%); text 296/300 agree (98.7%), 300/300 parsed (100.0%); unsteered 60/60 agree (100.0%), 60/60 parsed (100.0%); 60 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 donor patch (L6) | follows the donor on 98.2% (n=112 prompts where donor and prompt read differently) | >= 80% | pass |
| G4 fitting data | 464 centroid prompts from `../prompt_bank/data/t0_s0`; 7 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  92.9% [ 90.4,  95.2] (n=2968) |  97.1% [ 96.1,  98.0] | +3.19 [+2.88, +3.54] |
| moveto | 25 |  88.8% [ 86.0,  91.3] (n=2968) |  93.7% [ 92.0,  95.4] | +2.74 [+2.40, +3.13] |
| none | 25 |  55.4% [ 51.3,  59.3] (n=2968) |  60.5% [ 55.8,  65.0] | - |
| own | 25 |  92.1% [ 89.7,  94.4] (n=2968) |  97.1% [ 95.8,  98.1] | +3.13 [+2.80, +3.49] |
| text | 25 |  93.6% [ 91.5,  95.6] (n=2968) | - | +3.60 [+3.28, +3.97] |
| lineto_m | 25 |  87.8% [ 85.5,  89.9] (n=2968) |  92.6% [ 90.8,  94.3] | +2.71 [+2.36, +3.12] |
| fitline | 25 |  91.1% [ 88.6,  93.4] (n=2968) |  95.8% [ 94.6,  96.9] | +2.84 [+2.54, +3.19] |
| lineto | 25 |  82.8% [ 80.2,  85.4] (n=2968) |  87.5% [ 85.2,  89.7] | +2.18 [+1.83, +2.59] |
| sub1 | 25 |  84.1% [ 81.6,  86.5] (n=2968) |  88.9% [ 86.8,  91.0] | +2.22 [+1.89, +2.60] |
| sub4 | 25 |  88.3% [ 85.7,  90.6] (n=2968) |  92.9% [ 91.2,  94.5] | +2.63 [+2.31, +3.01] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +37.5 [+32.8, +42.2] | +40.5 [+34.7, +46.2] |
| replace - own | 25 |  +0.7 [ +0.0,  +1.5] |  +1.3 [ +0.1,  +2.6] |
| replace - text | 25 |  -0.7 [ -1.8,  +0.4] |  +0.8 [ -0.7,  +2.4] |
| replace - lineto_m | 25 |  +5.1 [ +3.4,  +6.7] |  +5.1 [ +2.8,  +7.3] |
| replace - fitline | 25 |  +1.8 [ +1.2,  +2.5] |  +4.0 [ +3.0,  +5.2] |
| replace - lineto | 25 | +10.1 [ +8.1, +12.1] | +12.1 [ +9.3, +14.7] |
| replace - sub1 | 25 |  +8.8 [ +6.9, +10.6] | +11.8 [ +9.2, +14.2] |
| replace - sub4 | 25 |  +4.6 [ +3.3,  +5.8] |  +6.6 [ +4.6,  +8.5] |
| replace: recovered share of the per-prompt patch | 25 | +1.02 [+1.00, +1.04] | - |
| moveto - none | 25 | +33.4 [+28.1, +38.6] | +35.6 [+29.4, +42.1] |
| moveto - own | 25 |  -3.3 [ -4.8,  -2.1] |  -3.5 [ -5.6,  -1.1] |
| moveto - text | 25 |  -4.8 [ -6.6,  -3.1] |  -4.0 [ -6.6,  -1.4] |
| moveto - lineto_m | 25 |  +1.0 [ -0.5,  +2.4] |  +0.3 [ -1.1,  +1.8] |
| moveto - fitline | 25 |  -2.3 [ -3.7,  -0.9] |  -0.8 [ -2.7,  +1.3] |
| moveto - lineto | 25 |  +6.0 [ +4.6,  +7.4] |  +7.3 [ +5.5,  +9.0] |
| moveto - sub1 | 25 |  +4.7 [ +3.2,  +6.2] |  +7.0 [ +5.1,  +8.8] |
| moveto - sub4 | 25 |  +0.5 [ -0.4,  +1.4] |  +1.8 [ +0.6,  +3.0] |
| moveto: recovered share of the per-prompt patch | 25 | +0.91 [+0.86, +0.94] | - |
| replace - text: (a) low-return far share | 25 |  -0.5 [ -5.9,  +5.2] |  -3.4 [ -7.1,  +0.6] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +0.8 [ -0.3,  +2.1] |  +1.5 [ +0.2,  +3.2] |
| moveto - text: (a) low-return far share | 25 |  -2.9 [ -8.1,  +1.6] |  -2.9 [ -8.2,  +2.1] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +0.0 [ -1.2,  +1.2] |  +0.7 [ -0.7,  +2.3] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs random (size-matched) | 19 | 92.9% | 61.2% | 56.7% | 0.05 (0.05) | 83.8%, 45.3%, 0.05 |
| moveto vs random (size-matched) | 19 | 88.8% | 61.2% | 56.7% | 0.05 (0.05) | 79.0%, 45.3%, 0.05 |
| replace vs shuffled curve | 19 | 92.9% | 65.7% | 57.8% | 0.05 (0.05) | 83.8%, 54.8%, 0.05 |
| moveto vs shuffled curve | 19 | 88.8% | 65.7% | 57.8% | 0.05 (0.05) | 79.0%, 54.8%, 0.05 |
| replace vs random (replace-sized) | 19 | 92.9% | 62.0% | 57.0% | 0.05 (0.05) | 83.8%, 46.6%, 0.05 |
| moveto vs random (replace-sized) | 19 | 88.8% | 62.0% | 57.0% | 0.05 (0.05) | 79.0%, 46.6%, 0.05 |
| replace vs shuffled curve (replace form) | 19 | 92.9% | 70.8% | 60.3% | 0.05 (0.05) | 83.8%, 62.4%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 88.8% | 70.8% | 60.3% | 0.05 (0.05) | 79.0%, 62.4%, 0.05 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  91.1% [ 86.3,  95.2] (n=1276) |  94.4% [ 90.5,  97.4] (n=1356) |
| moveto |  83.7% [ 77.5,  89.0] (n=1276) |  93.6% [ 89.4,  96.8] (n=1356) |
| own |  89.9% [ 84.6,  94.2] (n=1276) |  94.1% [ 90.4,  97.0] (n=1356) |
| text |  93.3% [ 88.9,  96.8] (n=1276) |  93.6% [ 89.7,  96.5] (n=1356) |
| lineto_m |  83.2% [ 76.5,  88.7] (n=1276) |  92.7% [ 88.6,  95.7] (n=1356) |
| fitline |  88.2% [ 83.5,  92.2] (n=1276) |  93.6% [ 89.5,  96.6] (n=1356) |
| none |  15.2% [  9.1,  21.8] (n=1276) |  90.9% [ 85.8,  95.0] (n=1356) |
| randto0 |  14.3% [  8.3,  20.9] (n=1276) |  88.8% [ 83.2,  93.1] (n=1356) |
| shufto0 |  44.6% [ 37.5,  50.9] (n=1276) |  78.9% [ 73.2,  83.8] (n=1356) |
| randrep0 |  14.6% [  8.6,  21.1] (n=1276) |  88.1% [ 82.5,  92.6] (n=1356) |
| shufrep0 |  63.6% [ 58.1,  68.3] (n=1276) |  70.1% [ 64.6,  74.7] (n=1356) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  86.6% [ 78.0,  93.8] (n=680) |  96.1% [ 93.8,  98.2] (n=596) |
| moveto |  84.9% [ 75.5,  92.7] (n=680) |  82.4% [ 74.1,  89.0] (n=596) |
| own |  86.2% [ 77.1,  93.8] (n=680) |  94.1% [ 90.5,  97.2] (n=596) |
| text |  88.2% [ 80.4,  94.8] (n=680) |  99.0% [ 97.7,  99.8] (n=596) |
| lineto_m |  86.2% [ 77.2,  93.6] (n=680) |  79.7% [ 68.9,  88.0] (n=596) |
| fitline |  86.8% [ 78.3,  93.8] (n=680) |  89.8% [ 86.2,  93.0] (n=596) |
| none |   8.8% [  2.3,  16.5] (n=680) |  22.5% [ 12.4,  32.1] (n=596) |
| randto0 |   5.1% [  0.5,  11.1] (n=680) |  24.8% [ 15.0,  33.6] (n=596) |
| shufto0 |  40.6% [ 31.0,  49.0] (n=680) |  49.2% [ 39.0,  58.1] (n=596) |
| randrep0 |   5.3% [  0.6,  11.3] (n=680) |  25.2% [ 15.5,  33.8] (n=596) |
| shufrep0 |  59.3% [ 50.0,  66.9] (n=680) |  68.6% [ 63.4,  73.2] (n=596) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  91.2% [ 87.2,  94.7] |  94.5% [ 92.1,  96.6] |
| moveto |  87.9% [ 84.1,  91.3] |  89.7% [ 86.5,  92.7] |
| own |  91.0% [ 87.3,  94.3] |  93.3% [ 90.4,  95.8] |
| text |  91.0% [ 87.3,  94.3] |  96.2% [ 94.1,  97.9] |
| lineto_m |  86.5% [ 82.7,  89.8] |  89.2% [ 86.5,  91.7] |
| fitline |  89.6% [ 85.6,  93.0] |  92.5% [ 90.0,  94.7] |
| none |  55.6% [ 51.1,  59.9] |  55.3% [ 50.7,  59.8] |
| randto0 |  55.5% [ 50.4,  60.5] |  51.5% [ 46.1,  56.5] |
| shufto0 |  63.5% [ 60.7,  66.1] |  61.9% [ 58.6,  65.1] |
| randrep0 |  55.1% [ 49.9,  60.0] |  51.5% [ 46.2,  56.6] |
| shufrep0 |  66.4% [ 64.0,  68.4] |  67.7% [ 65.7,  69.7] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  93.5% [ 90.2,  96.3] (n=1564) |  92.2% [ 88.6,  95.7] (n=1404) |
| moveto |  87.1% [ 83.3,  90.6] (n=1564) |  90.7% [ 86.9,  94.2] (n=1404) |
| own |  92.9% [ 89.7,  95.7] (n=1564) |  91.3% [ 87.6,  94.8] (n=1404) |
| text |  94.4% [ 91.7,  96.8] (n=1564) |  92.7% [ 89.4,  95.8] (n=1404) |
| lineto_m |  86.1% [ 83.0,  88.8] (n=1564) |  89.8% [ 86.5,  93.3] (n=1404) |
| fitline |  90.7% [ 87.1,  93.9] (n=1564) |  91.5% [ 87.9,  94.7] (n=1404) |
| none |  61.0% [ 55.9,  66.0] (n=1564) |  49.2% [ 43.2,  54.8] (n=1404) |
| randto0 |  61.1% [ 56.2,  65.9] (n=1564) |  45.0% [ 37.8,  51.9] (n=1404) |
| shufto0 |  64.1% [ 60.4,  67.8] (n=1564) |  61.1% [ 57.6,  64.2] (n=1404) |
| randrep0 |  60.7% [ 55.8,  65.5] (n=1564) |  45.1% [ 37.9,  51.9] (n=1404) |
| shufrep0 |  66.8% [ 64.1,  69.2] (n=1564) |  67.4% [ 65.0,  69.6] (n=1404) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  25.5% [ 13.6,  36.8] (n=208) |  89.0% [ 83.8,  93.3] (n=1630) |
| moveto |  23.1% [ 13.0,  32.5] (n=208) |  87.7% [ 82.3,  92.3] (n=1630) |
| own |  26.9% [ 16.7,  37.1] (n=208) |  88.7% [ 83.5,  93.2] (n=1630) |
| text |  26.0% [ 15.7,  35.9] (n=208) |  89.4% [ 84.8,  93.4] (n=1630) |
| lineto_m |  24.0% [ 13.3,  34.7] (n=208) |  88.2% [ 82.9,  92.6] (n=1630) |
| fitline |  24.0% [ 13.3,  34.7] (n=208) |  89.0% [ 83.9,  93.2] (n=1630) |
| none |  13.5% [  4.3,  23.3] (n=208) |  54.2% [ 43.1,  65.1] (n=1630) |
| randto0 |  15.4% [  5.6,  25.5] (n=208) |  51.9% [ 40.5,  62.9] (n=1630) |
| shufto0 |   8.2% [  2.2,  15.1] (n=208) |  60.3% [ 52.5,  66.9] (n=1630) |
| randrep0 |  16.3% [  6.1,  27.0] (n=208) |  51.4% [ 40.1,  62.3] (n=1630) |
| shufrep0 |   4.3% [  1.6,   7.2] (n=208) |  62.2% [ 56.2,  67.4] (n=1630) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 12.4% |  83.8% [ 80.5,  87.0] |
| moveto | 14.8% |  79.0% [ 75.5,  82.4] |
| own | 13.4% |  82.5% [ 78.9,  85.9] |
| text | 13.2% |  83.1% [ 79.6,  86.4] |
| lineto_m | 13.5% |  78.7% [ 75.5,  81.7] |
| fitline | 15.4% |  79.8% [ 76.3,  83.1] |
| none | 22.9% |  43.4% [ 37.9,  48.8] |
| randto0 | 23.9% |  41.6% [ 36.0,  47.3] |
| shufto0 | 22.0% |  51.2% [ 47.0,  55.2] |
| randrep0 | 24.3% |  41.4% [ 35.8,  47.0] |
| shufrep0 | 14.6% |  58.5% [ 55.9,  61.0] |
