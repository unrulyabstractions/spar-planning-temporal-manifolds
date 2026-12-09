# Report card: public_health_unitfix, experiment m1, layer 20

95 high-return prompts (69 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 81.5% (l >= 0.1, n=65) vs 0.0% (l <= -0.1, n=30): gap 81.5 points | >= 50 points | pass |
| G2 readout = choice | replace 304/305 agree (99.7%), 305/305 parsed (100.0%); text 298/305 agree (97.7%), 305/305 parsed (100.0%); unsteered 61/61 agree (100.0%), 61/61 parsed (100.0%); 61 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 | not found in the run's files | | MISSING |
| G4 fitting data | 471 centroid prompts from `../prompt_bank/data/t0_s0`; 0 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  73.3% [ 64.5,  81.5] (n=2205) |  85.0% [ 80.0,  90.2] | +2.24 [+0.76, +3.85] |
| moveto | 25 |  73.7% [ 65.4,  81.3] (n=2205) |  84.8% [ 80.3,  89.5] | +2.54 [+1.62, +3.59] |
| none | 25 |  64.8% [ 54.7,  74.1] (n=2205) |  80.0% [ 74.1,  85.9] | - |
| own | 25 |  71.2% [ 62.8,  79.0] (n=2205) |  87.8% [ 83.6,  91.7] | +1.87 [+0.64, +3.30] |
| text | 25 |  71.8% [ 63.7,  79.8] (n=2205) | - | +2.15 [+0.82, +3.58] |
| fitline | 25 |  73.0% [ 64.0,  81.1] (n=2205) |  83.8% [ 78.4,  89.1] | +1.97 [+0.59, +3.50] |
| sub1 | 25 |  69.0% [ 60.2,  77.4] (n=2205) |  82.1% [ 77.1,  87.2] | +1.08 [+0.59, +1.64] |
| sub4 | 25 |  69.6% [ 60.9,  77.9] (n=2205) |  82.9% [ 77.7,  88.2] | +1.28 [+0.67, +2.02] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 |  +8.5 [ +0.8, +16.8] |  +7.6 [ -0.6, +16.2] |
| replace - own | 25 |  +2.1 [ -2.6,  +7.0] |  +2.2 [ -2.5,  +7.1] |
| replace - text | 25 |  +1.5 [ -3.7,  +7.1] |  +2.1 [ -3.3,  +8.0] |
| replace - fitline | 25 |  +0.3 [ -1.2,  +2.0] |  +0.7 [ -0.6,  +2.3] |
| replace - sub1 | 25 |  +4.3 [ -2.3, +10.7] |  +3.9 [ -2.6, +10.6] |
| replace - sub4 | 25 |  +3.7 [ -2.6, +10.0] |  +3.4 [ -3.2,  +9.9] |
| replace: recovered share of the per-prompt patch | 25 | +1.33 [+0.46, +3.31] | - |
| moveto - none | 25 |  +8.9 [ +4.4, +13.8] |  +8.1 [ +3.6, +13.1] |
| moveto - own | 25 |  +2.5 [ -1.4,  +6.2] |  +2.7 [ -1.3,  +6.7] |
| moveto - text | 25 |  +1.8 [ -3.0,  +6.5] |  +2.6 [ -2.3,  +7.5] |
| moveto - fitline | 25 |  +0.6 [ -4.3,  +6.0] |  +1.2 [ -3.8,  +6.4] |
| moveto - sub1 | 25 |  +4.6 [ +2.4,  +7.2] |  +4.4 [ +2.2,  +6.9] |
| moveto - sub4 | 25 |  +4.1 [ +1.8,  +6.5] |  +3.9 [ +1.7,  +6.3] |
| moveto: recovered share of the per-prompt patch | 25 | +1.39 [+0.87, +5.30] | - |
| replace - text: (a) low-return far share | 25 |  +0.5 [ -3.6,  +5.6] |  -0.5 [ -4.7,  +4.2] |
| replace - text: (b) same-side pairs keeping their side | 25 |  -1.0 [ -5.9,  +4.1] |  -0.5 [ -5.7,  +4.8] |
| moveto - text: (a) low-return far share | 25 |  +0.5 [ -7.4,  +7.1] |  -1.4 [ -9.2,  +4.4] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +5.8 [ +1.2, +10.4] |  +6.7 [ +1.9, +11.7] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs shuffled curve (replace form) | 19 | 73.3% | 70.8% | 68.7% | 0.05 (0.05) | 72.3%, 69.7%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 73.7% | 70.8% | 68.7% | 0.05 (0.05) | 72.8%, 69.7%, 0.05 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  53.0% [ 35.0,  69.6] (n=557) |  80.2% [ 70.3,  89.0] (n=1648) |
| moveto |  34.5% [ 22.3,  47.9] (n=557) |  86.9% [ 78.5,  94.0] (n=1648) |
| own |  37.9% [ 23.1,  54.8] (n=557) |  82.4% [ 73.5,  90.2] (n=1648) |
| text |  44.3% [ 28.9,  63.0] (n=557) |  81.1% [ 73.1,  88.6] (n=1648) |
| fitline |  52.2% [ 33.9,  69.2] (n=557) |  80.0% [ 70.2,  88.9] (n=1648) |
| none |   5.0% [  0.7,  12.0] (n=557) |  85.0% [ 75.2,  93.8] (n=1648) |
| shufrep0 |  46.0% [ 29.8,  61.8] (n=557) |  77.9% [ 68.1,  86.3] (n=1648) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  51.2% [ 31.8,  69.9] (n=488) |  65.2% [ 36.9,  81.6] (n=69) |
| moveto |  31.4% [ 18.0,  45.5] (n=488) |  56.5% [ 27.8,  77.0] (n=69) |
| own |  35.0% [ 17.7,  53.6] (n=488) |  58.0% [ 31.8,  76.3] (n=69) |
| text |  39.3% [ 22.4,  59.6] (n=488) |  79.7% [ 59.5,  91.8] (n=69) |
| fitline |  52.5% [ 32.4,  71.7] (n=488) |  50.7% [ 18.5,  81.2] (n=69) |
| none |   0.0% [  0.0,   0.0] (n=488) |  40.6% [  7.7,  74.1] (n=69) |
| shufrep0 |  44.7% [ 26.9,  62.2] (n=488) |  55.1% [ 34.2,  77.4] (n=69) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  62.5% [ 49.1,  74.7] |  80.4% [ 71.8,  88.3] |
| moveto |  67.2% [ 54.7,  78.1] |  77.9% [ 69.3,  85.6] |
| own |  66.4% [ 53.8,  77.5] |  74.3% [ 65.5,  83.2] |
| text |  61.0% [ 49.0,  72.1] |  79.0% [ 70.4,  87.3] |
| fitline |  61.7% [ 48.0,  74.2] |  80.5% [ 71.8,  88.0] |
| none |  63.8% [ 50.8,  75.9] |  65.4% [ 54.8,  75.6] |
| shufrep0 |  60.9% [ 48.1,  72.2] |  75.7% [ 67.1,  83.2] |

### regime

| arm | both | near_only | none |
|---|---|---|---|
| replace |  77.5% [ 67.3,  87.0] (n=1544) |  60.5% [ 42.2,  76.8] (n=532) |  75.2% [ 46.0, 100.0] (n=129) |
| moveto |  84.1% [ 74.9,  91.6] (n=1544) |  45.7% [ 31.3,  59.3] (n=532) |  64.3% [ 34.4,  93.8] (n=129) |
| own |  79.4% [ 69.6,  87.5] (n=1544) |  50.9% [ 33.5,  69.2] (n=532) |  55.8% [ 34.2,  79.1] (n=129) |
| text |  79.3% [ 70.5,  87.1] (n=1544) |  50.9% [ 32.5,  70.6] (n=532) |  69.0% [ 39.9,  98.5] (n=129) |
| fitline |  77.8% [ 67.4,  87.2] (n=1544) |  58.8% [ 41.2,  75.3] (n=532) |  74.4% [ 44.6,  96.9] (n=129) |
| none |  81.3% [ 70.8,  90.5] (n=1544) |  22.9% [ 13.1,  32.9] (n=532) |  39.5% [ 28.6,  50.0] (n=129) |
| shufrep0 |  77.7% [ 67.6,  86.5] (n=1544) |  51.5% [ 36.2,  66.1] (n=532) |  51.2% [ 34.4,  64.2] (n=129) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  54.6% [ 40.7,  68.5] (n=218) |  71.4% [ 61.2,  80.8] (n=1963) |
| moveto |  54.6% [ 40.4,  68.8] (n=218) |  71.9% [ 61.9,  80.8] (n=1963) |
| own |  47.7% [ 34.1,  61.9] (n=218) |  69.1% [ 59.2,  78.3] (n=1963) |
| text |  54.1% [ 40.3,  67.9] (n=218) |  69.3% [ 59.9,  78.5] (n=1963) |
| fitline |  49.1% [ 34.0,  63.6] (n=218) |  72.4% [ 61.9,  81.8] (n=1963) |
| none |   1.8% [  0.0,   6.5] (n=218) |  62.5% [ 50.4,  73.7] (n=1963) |
| shufrep0 |  25.7% [ 15.5,  36.4] (n=218) |  70.2% [ 60.2,  79.2] (n=1963) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 2.1% |  72.3% [ 63.5,  80.8] |
| moveto | 1.5% |  72.8% [ 64.6,  80.4] |
| own | 1.7% |  70.1% [ 61.7,  78.0] |
| text | 2.7% |  70.2% [ 61.8,  78.3] |
| fitline | 2.1% |  71.7% [ 62.7,  79.8] |
| none | 1.0% |  64.7% [ 54.7,  74.1] |
| shufrep0 | 2.0% |  68.9% [ 60.3,  76.9] |
