# Report card: gpu_nothink, experiment 9a, layer 26

62 high-return prompts (31 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_exp9a`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 75.0% (l >= 0.1, n=20) vs 17.9% (l <= -0.1, n=28): gap 57.1 points | >= 50 points | pass |
| G3 donor patch (L13) | follows the donor on 100.0% (n=42 prompts where donor and prompt read differently) | >= 80% | pass |
| G2 | not found in the run's files | | MISSING |
| G4 | not found in the run's files | | MISSING |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  86.9% [ 82.0,  91.4] (n=1312) |  91.5% [ 88.6,  94.1] | +10.48 [+8.07, +12.93] |
| moveto | 25 |  79.4% [ 72.5,  85.8] (n=1312) |  84.5% [ 79.1,  89.4] | +8.35 [+5.84, +10.85] |
| none | 25 |  53.5% [ 47.0,  60.5] (n=1312) |  60.8% [ 52.9,  68.6] | - |
| own | 25 |  87.0% [ 82.3,  91.6] (n=1312) |  92.5% [ 89.8,  95.0] | +10.52 [+7.87, +13.18] |
| text | 25 |  90.4% [ 85.4,  94.9] (n=1312) | - | +11.82 [+9.29, +14.32] |
| fitline | 25 |  81.5% [ 75.1,  86.7] (n=1312) |  85.3% [ 81.3,  88.9] | +8.73 [+6.27, +11.03] |
| lineto | 25 |  68.3% [ 61.4,  74.7] (n=1312) |  74.2% [ 68.2,  79.7] | +5.03 [+2.78, +7.34] |
| sub1 | 25 |  68.3% [ 61.4,  74.9] (n=1312) |  74.1% [ 67.8,  79.6] | +5.03 [+2.88, +7.06] |
| sub4 | 25 |  75.4% [ 68.8,  81.2] (n=1312) |  80.4% [ 75.3,  85.0] | +7.06 [+4.82, +9.23] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +33.4 [+24.9, +41.9] | +33.6 [+25.3, +42.2] |
| replace - own | 25 |  -0.1 [ -2.0,  +1.9] |  -0.4 [ -2.2,  +1.4] |
| replace - text | 25 |  -3.5 [ -6.7,  -0.4] |  -3.7 [ -6.8,  -0.8] |
| replace - fitline | 25 |  +5.4 [ +3.1,  +7.9] |  +5.5 [ +3.2,  +8.2] |
| replace - lineto | 25 | +18.6 [+14.1, +23.4] | +18.6 [+13.9, +23.5] |
| replace - sub1 | 25 | +18.6 [+13.6, +23.8] | +18.8 [+13.9, +23.9] |
| replace - sub4 | 25 | +11.5 [ +8.2, +15.0] | +11.2 [ +7.9, +14.7] |
| replace: recovered share of the per-prompt patch | 25 | +1.00 [+0.94, +1.06] | - |
| moveto - none | 25 | +25.9 [+16.7, +35.4] | +26.1 [+16.9, +35.4] |
| moveto - own | 25 |  -7.5 [-12.0,  -3.7] |  -7.9 [-12.5,  -4.1] |
| moveto - text | 25 | -11.0 [-16.6,  -5.8] | -11.3 [-16.9,  -6.2] |
| moveto - fitline | 25 |  -2.1 [ -5.3,  +1.3] |  -2.1 [ -4.9,  +0.9] |
| moveto - lineto | 25 | +11.1 [ +7.5, +14.9] | +11.1 [ +7.2, +15.2] |
| moveto - sub1 | 25 | +11.1 [ +6.9, +15.5] | +11.3 [ +7.1, +15.6] |
| moveto - sub4 | 25 |  +4.0 [ +2.1,  +6.1] |  +3.7 [ +1.6,  +5.8] |
| moveto: recovered share of the per-prompt patch | 25 | +0.77 [+0.62, +0.89] | - |
| replace - text: (a) low-return far share | 25 |  +0.8 [ -2.5,  +5.0] |  +0.8 [ +0.0,  +2.6] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +2.6 [ -0.7,  +6.0] |  +1.5 [ -1.3,  +4.8] |
| moveto - text: (a) low-return far share | 25 |  +2.5 [ -2.5, +10.2] |  +4.2 [ +0.0, +13.2] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +1.5 [ -1.5,  +4.9] |  +0.9 [ -2.1,  +4.1] |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  85.4% [ 76.9,  91.9] (n=556) |  90.1% [ 81.4,  97.2] (n=586) |
| moveto |  74.3% [ 60.5,  84.8] (n=556) |  89.1% [ 80.7,  95.8] (n=586) |
| own |  87.6% [ 79.3,  94.0] (n=556) |  87.5% [ 78.7,  95.2] (n=586) |
| text |  95.1% [ 90.2,  99.0] (n=556) |  87.5% [ 77.9,  95.5] (n=586) |
| fitline |  74.6% [ 63.3,  83.4] (n=556) |  89.8% [ 80.3,  97.4] (n=586) |
| none |  23.0% [  8.9,  39.6] (n=556) |  82.3% [ 71.4,  92.2] (n=586) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  90.4% [ 80.0,  96.7] (n=376) |  75.0% [ 59.4,  87.7] (n=180) |
| moveto |  85.9% [ 73.1,  94.0] (n=376) |  50.0% [ 23.6,  72.7] (n=180) |
| own |  93.4% [ 84.0,  99.1] (n=376) |  75.6% [ 57.5,  88.0] (n=180) |
| text |  93.6% [ 85.8,  99.3] (n=376) |  98.3% [ 96.2, 100.0] (n=180) |
| fitline |  85.4% [ 75.6,  92.5] (n=376) |  52.2% [ 28.7,  71.4] (n=180) |
| none |  18.1% [  2.2,  38.2] (n=376) |  33.3% [  8.1,  58.3] (n=180) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  84.8% [ 78.1,  90.6] |  89.0% [ 83.1,  94.4] |
| moveto |  77.1% [ 70.0,  83.6] |  81.7% [ 72.7,  89.7] |
| own |  85.4% [ 78.0,  91.6] |  88.6% [ 82.6,  93.9] |
| text |  90.7% [ 84.0,  96.0] |  90.1% [ 84.0,  95.7] |
| fitline |  80.0% [ 72.4,  86.5] |  82.9% [ 76.0,  89.0] |
| none |  52.6% [ 45.4,  60.6] |  54.4% [ 46.6,  61.9] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  79.6% [ 71.7,  87.3] (n=548) |  92.1% [ 87.1,  96.3] (n=764) |
| moveto |  69.0% [ 56.4,  80.3] (n=548) |  86.9% [ 80.7,  92.3] (n=764) |
| own |  78.5% [ 71.5,  85.7] (n=548) |  93.1% [ 88.3,  97.3] (n=764) |
| text |  85.6% [ 75.7,  93.7] (n=548) |  93.8% [ 89.3,  98.2] (n=764) |
| fitline |  71.9% [ 61.3,  81.6] (n=548) |  88.4% [ 83.5,  92.6] (n=764) |
| none |  62.0% [ 53.3,  70.9] (n=548) |  47.4% [ 38.0,  56.5] (n=764) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |   4.2% [  0.0,  13.2] (n=120) |  85.0% [ 76.5,  92.1] (n=804) |
| moveto |   5.8% [  0.0,  18.4] (n=120) |  81.7% [ 72.8,  89.7] (n=804) |
| own |   5.0% [  0.0,  15.8] (n=120) |  86.4% [ 77.7,  93.5] (n=804) |
| text |   3.3% [  0.0,   8.9] (n=120) |  85.8% [ 76.6,  93.3] (n=804) |
| fitline |   3.3% [  0.0,  10.5] (n=120) |  82.3% [ 73.6,  90.0] (n=804) |
| none |   3.3% [  0.0,  10.5] (n=120) |  46.1% [ 30.2,  62.6] (n=804) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 1.6% |  86.1% [ 81.1,  90.6] |
| moveto | 2.2% |  78.5% [ 71.4,  85.1] |
| own | 1.3% |  86.4% [ 81.6,  91.3] |
| text | 1.2% |  89.8% [ 84.7,  94.4] |
| fitline | 1.9% |  80.6% [ 74.1,  86.0] |
| none | 3.2% |  52.4% [ 46.0,  59.6] |
