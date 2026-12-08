# Report card: city_values, experiment m1, layer 20

114 high-return prompts (84 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 89.7% (l >= 0.1, n=78) vs 0.0% (l <= -0.1, n=34): gap 89.7 points | >= 50 points | pass |
| G2 readout = choice | replace 305/305 agree (100.0%), 305/305 parsed (100.0%); text 304/305 agree (99.7%), 305/305 parsed (100.0%); unsteered 61/61 agree (100.0%), 61/61 parsed (100.0%); 61 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 | not found in the run's files | | MISSING |
| G4 fitting data | 471 centroid prompts from `../prompt_bank/data/t0_s0`; 0 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  99.3% [ 98.8,  99.7] (n=2528) |  88.4% [ 84.4,  92.1] | +9.77 [+7.55, +12.11] |
| moveto | 25 |  85.4% [ 79.3,  90.7] (n=2528) |  94.0% [ 91.4,  96.2] | +5.09 [+3.47, +6.92] |
| none | 25 |  70.7% [ 63.8,  77.2] (n=2528) |  79.4% [ 73.8,  84.3] | - |
| own | 25 |  85.5% [ 80.2,  90.1] (n=2528) |  96.6% [ 95.2,  97.7] | +4.83 [+3.03, +6.75] |
| text | 25 |  88.6% [ 84.4,  92.4] (n=2528) | - | +5.83 [+3.93, +7.80] |
| lineto_m | 25 |  84.7% [ 79.9,  89.1] (n=2528) |  91.7% [ 89.4,  93.8] | +5.13 [+3.59, +6.81] |
| fitline | 25 |  96.0% [ 94.6,  97.2] (n=2528) |  86.9% [ 83.2,  90.2] | +8.43 [+6.39, +10.61] |
| lineto | 25 |  78.6% [ 72.7,  84.0] (n=2528) |  87.2% [ 84.4,  90.1] | +2.93 [+1.79, +4.28] |
| sub1 | 25 |  79.6% [ 73.6,  85.1] (n=2528) |  88.2% [ 85.0,  91.1] | +3.21 [+2.04, +4.46] |
| sub4 | 25 |  82.9% [ 76.7,  88.5] (n=2528) |  91.6% [ 88.7,  94.3] | +4.29 [+2.97, +5.77] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +28.6 [+22.0, +35.4] | +28.5 [+22.0, +35.4] |
| replace - own | 25 | +13.8 [ +9.2, +19.2] | +13.8 [ +9.2, +19.1] |
| replace - text | 25 | +10.7 [ +6.9, +14.9] | +10.8 [ +7.0, +15.1] |
| replace - lineto_m | 25 | +14.6 [+10.2, +19.3] | +14.6 [+10.3, +19.3] |
| replace - fitline | 25 |  +3.3 [ +2.3,  +4.5] |  +3.5 [ +2.3,  +4.7] |
| replace - lineto | 25 | +20.7 [+15.2, +26.6] | +20.7 [+15.2, +26.6] |
| replace - sub1 | 25 | +19.7 [+14.2, +25.8] | +19.7 [+14.2, +25.7] |
| replace - sub4 | 25 | +16.4 [+10.8, +22.7] | +16.4 [+10.8, +22.7] |
| replace: recovered share of the per-prompt patch | 25 | +1.94 [+1.54, +2.67] | - |
| moveto - none | 25 | +14.6 [+10.0, +20.3] | +14.6 [ +9.9, +20.3] |
| moveto - own | 25 |  -0.1 [ -2.3,  +1.9] |  -0.2 [ -2.4,  +1.9] |
| moveto - text | 25 |  -3.2 [ -6.0,  -0.7] |  -3.1 [ -5.8,  -0.6] |
| moveto - lineto_m | 25 |  +0.6 [ -1.7,  +3.0] |  +0.7 [ -1.6,  +3.1] |
| moveto - fitline | 25 | -10.6 [-16.4,  -5.4] | -10.4 [-16.2,  -5.3] |
| moveto - lineto | 25 |  +6.8 [ +4.8,  +9.0] |  +6.8 [ +4.7,  +9.0] |
| moveto - sub1 | 25 |  +5.8 [ +3.6,  +8.3] |  +5.8 [ +3.6,  +8.4] |
| moveto - sub4 | 25 |  +2.5 [ +1.1,  +4.1] |  +2.5 [ +1.1,  +4.1] |
| moveto: recovered share of the per-prompt patch | 25 | +0.99 [+0.85, +1.17] | - |
| replace - text: (a) low-return far share | 25 | -10.9 [-23.5,  +3.4] |  -9.8 [-22.4,  +4.2] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +6.7 [ +3.4, +10.8] |  +6.8 [ +3.5, +11.0] |
| moveto - text: (a) low-return far share | 25 | -19.6 [-30.0,  -9.2] | -19.6 [-29.3,  -9.8] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  -2.1 [ -5.6,  +0.8] |  -2.0 [ -5.4,  +0.8] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs random (size-matched) | 19 | 99.3% | 70.8% | 70.7% | 0.05 (0.05) | 99.2%, 70.8%, 0.05 |
| moveto vs random (size-matched) | 19 | 85.4% | 70.8% | 70.7% | 0.05 (0.05) | 85.3%, 70.8%, 0.05 |
| replace vs shuffled curve | 19 | 99.3% | 74.9% | 70.6% | 0.05 (0.05) | 99.2%, 74.8%, 0.05 |
| moveto vs shuffled curve | 19 | 85.4% | 74.9% | 70.6% | 0.05 (0.05) | 85.3%, 74.8%, 0.05 |
| replace vs random (replace-sized) | 19 | 99.3% | 71.4% | 70.7% | 0.05 (0.05) | 99.2%, 71.4%, 0.05 |
| moveto vs random (replace-sized) | 19 | 85.4% | 71.4% | 70.7% | 0.05 (0.05) | 85.3%, 71.4%, 0.05 |
| replace vs shuffled curve (replace form) | 19 | 99.3% | 83.6% | 74.8% | 0.05 (0.05) | 99.2%, 83.5%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 85.4% | 83.6% | 74.8% | 0.05 (0.05) | 85.3%, 83.5%, 0.05 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  97.2% [ 95.2,  98.7] (n=601) |  99.9% [ 99.8, 100.0] (n=1927) |
| moveto |  66.7% [ 52.5,  81.2] (n=601) |  91.2% [ 84.4,  96.6] (n=1927) |
| own |  66.4% [ 52.8,  80.1] (n=601) |  91.4% [ 86.0,  95.7] (n=1927) |
| text |  73.7% [ 61.9,  86.1] (n=601) |  93.3% [ 89.1,  96.5] (n=1927) |
| lineto_m |  68.2% [ 56.2,  80.5] (n=601) |  89.9% [ 84.1,  94.6] (n=1927) |
| fitline |  83.5% [ 78.8,  87.7] (n=601) |  99.8% [ 99.6, 100.0] (n=1927) |
| none |   6.3% [  1.7,  12.6] (n=601) |  90.8% [ 83.8,  96.5] (n=1927) |
| randto0 |   6.3% [  1.7,  12.6] (n=601) |  90.8% [ 83.8,  96.5] (n=1927) |
| shufto0 |  34.3% [ 22.9,  45.8] (n=601) |  87.5% [ 80.5,  93.2] (n=1927) |
| randrep0 |   6.3% [  1.7,  12.6] (n=601) |  90.8% [ 83.8,  96.5] (n=1927) |
| shufrep0 |  63.1% [ 58.3,  66.8] (n=601) |  88.5% [ 85.6,  91.0] (n=1927) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  97.7% [ 95.2,  99.7] (n=385) |  96.3% [ 92.3,  98.7] (n=216) |
| moveto |  49.9% [ 28.3,  71.2] (n=385) |  96.8% [ 93.0,  98.9] (n=216) |
| own |  50.6% [ 30.1,  71.0] (n=385) |  94.4% [ 88.7,  97.7] (n=216) |
| text |  59.0% [ 39.9,  76.8] (n=385) | 100.0% [100.0, 100.0] (n=216) |
| lineto_m |  60.3% [ 42.5,  77.5] (n=385) |  82.4% [ 69.0,  90.2] (n=216) |
| fitline |  85.5% [ 81.5,  90.6] (n=385) |  80.1% [ 66.0,  88.3] (n=216) |
| none |   0.0% [  0.0,   0.0] (n=385) |  17.6% [  5.1,  34.7] (n=216) |
| randto0 |   0.0% [  0.0,   0.0] (n=385) |  17.6% [  5.1,  34.7] (n=216) |
| shufto0 |  35.3% [ 20.1,  50.3] (n=385) |  32.4% [ 15.8,  49.1] (n=216) |
| randrep0 |   0.0% [  0.0,   0.0] (n=385) |  17.6% [  5.1,  34.7] (n=216) |
| shufrep0 |  72.5% [ 69.1,  75.6] (n=385) |  46.3% [ 36.6,  53.7] (n=216) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  99.6% [ 99.2,  99.9] |  99.0% [ 98.1,  99.7] |
| moveto |  81.7% [ 73.9,  88.7] |  89.0% [ 82.1,  94.9] |
| own |  83.2% [ 77.2,  88.8] |  87.7% [ 81.8,  93.1] |
| text |  87.1% [ 81.9,  91.6] |  90.1% [ 84.9,  94.7] |
| lineto_m |  83.4% [ 77.5,  88.6] |  86.1% [ 80.0,  91.3] |
| fitline |  96.0% [ 94.5,  97.4] |  95.9% [ 94.1,  97.4] |
| none |  67.7% [ 58.9,  75.4] |  73.8% [ 66.0,  80.8] |
| randto0 |  67.7% [ 58.9,  75.4] |  73.8% [ 66.0,  80.8] |
| shufto0 |  71.9% [ 64.5,  78.9] |  77.9% [ 71.1,  83.8] |
| randrep0 |  67.7% [ 58.9,  75.4] |  73.8% [ 66.0,  80.8] |
| shufrep0 |  82.2% [ 78.6,  85.9] |  82.7% [ 78.7,  86.4] |

### regime

| arm | both | near_only | none |
|---|---|---|---|
| replace |  99.4% [ 99.0,  99.8] (n=1593) |  99.2% [ 98.1, 100.0] (n=722) |  98.6% [ 95.3, 100.0] (n=213) |
| moveto |  99.6% [ 99.2,  99.8] (n=1593) |  63.0% [ 47.8,  77.3] (n=722) |  54.9% [ 37.7,  73.8] (n=213) |
| own |  96.7% [ 94.4,  98.7] (n=1593) |  69.4% [ 58.0,  80.7] (n=722) |  55.9% [ 39.5,  74.6] (n=213) |
| text |  97.9% [ 96.0,  99.4] (n=1593) |  77.1% [ 68.3,  85.9] (n=722) |  58.2% [ 43.4,  75.6] (n=213) |
| lineto_m |  96.9% [ 95.7,  97.9] (n=1593) |  65.0% [ 54.9,  74.9] (n=722) |  60.6% [ 47.2,  74.8] (n=213) |
| fitline |  97.6% [ 96.4,  98.5] (n=1593) |  93.4% [ 90.0,  96.6] (n=722) |  93.0% [ 87.6,  97.9] (n=213) |
| none |  88.8% [ 83.7,  93.3] (n=1593) |  37.3% [ 28.2,  46.2] (n=722) |  48.8% [ 36.5,  60.7] (n=213) |
| randto0 |  88.8% [ 83.7,  93.3] (n=1593) |  37.3% [ 28.2,  46.2] (n=722) |  48.8% [ 36.5,  60.7] (n=213) |
| shufto0 |  88.9% [ 84.2,  93.1] (n=1593) |  51.1% [ 40.6,  60.8] (n=722) |  50.7% [ 37.0,  64.4] (n=213) |
| randrep0 |  88.8% [ 83.7,  93.3] (n=1593) |  37.3% [ 28.2,  46.2] (n=722) |  48.8% [ 36.5,  60.7] (n=213) |
| shufrep0 |  87.3% [ 83.1,  91.3] (n=1593) |  74.2% [ 70.2,  78.4] (n=722) |  73.7% [ 69.0,  77.6] (n=213) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  72.8% [ 57.1,  87.5] (n=92) |  99.5% [ 98.9,  99.9] (n=1977) |
| moveto |  64.1% [ 47.9,  78.4] (n=92) |  81.6% [ 73.5,  88.7] (n=1977) |
| own |  69.6% [ 53.3,  83.8] (n=92) |  82.0% [ 74.9,  88.2] (n=1977) |
| text |  83.7% [ 68.4,  94.7] (n=92) |  85.5% [ 79.6,  90.5] (n=1977) |
| lineto_m |  10.9% [  0.0,  29.5] (n=92) |  85.0% [ 78.4,  90.5] (n=1977) |
| fitline |   6.5% [  0.0,  14.8] (n=92) |  97.0% [ 95.2,  98.5] (n=1977) |
| none |   0.0% [  0.0,   0.0] (n=92) |  71.6% [ 60.6,  80.8] (n=1977) |
| randto0 |   0.0% [  0.0,   0.0] (n=92) |  71.6% [ 60.6,  80.8] (n=1977) |
| shufto0 |  19.6% [ 14.6,  23.6] (n=92) |  77.2% [ 68.9,  84.4] (n=1977) |
| randrep0 |   0.0% [  0.0,   0.0] (n=92) |  71.6% [ 60.6,  80.8] (n=1977) |
| shufrep0 |  19.6% [ 15.3,  23.5] (n=92) |  87.6% [ 84.7,  90.4] (n=1977) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 0.1% |  99.2% [ 98.8,  99.6] |
| moveto | 0.1% |  85.3% [ 79.3,  90.7] |
| own | 0.2% |  85.5% [ 80.2,  90.1] |
| text | 0.2% |  88.4% [ 84.3,  92.2] |
| lineto_m | 0.2% |  84.6% [ 79.8,  89.0] |
| fitline | 0.3% |  95.8% [ 94.3,  97.0] |
| none | 0.0% |  70.7% [ 63.8,  77.2] |
| randto0 | 0.0% |  70.7% [ 63.8,  77.2] |
| shufto0 | 0.1% |  74.8% [ 68.9,  80.3] |
| randrep0 | 0.0% |  70.7% [ 63.8,  77.2] |
| shufrep0 | 0.2% |  82.4% [ 79.3,  85.7] |
