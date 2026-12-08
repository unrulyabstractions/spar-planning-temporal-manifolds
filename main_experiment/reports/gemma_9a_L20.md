# Report card: gpu_nothink, experiment 9a, layer 20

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
| replace | 25 |  87.1% [ 81.7,  92.2] (n=1312) |  94.6% [ 92.1,  96.8] | +10.80 [+8.00, +13.53] |
| moveto | 25 |  87.2% [ 81.6,  92.2] (n=1312) |  94.7% [ 92.5,  96.6] | +10.84 [+8.09, +13.58] |
| none | 25 |  53.5% [ 47.0,  60.5] (n=1312) |  60.8% [ 52.9,  68.6] | - |
| own | 25 |  86.3% [ 80.5,  91.5] (n=1312) |  94.1% [ 91.7,  96.2] | +10.74 [+7.93, +13.48] |
| text | 25 |  90.4% [ 85.4,  94.9] (n=1312) | - | +11.82 [+9.29, +14.32] |
| lineto_m | 25 |  81.7% [ 76.0,  87.1] (n=1312) |  88.4% [ 84.5,  91.9] | +9.07 [+6.12, +12.10] |
| fitline | 25 |  79.9% [ 74.1,  85.2] (n=1312) |  85.8% [ 81.7,  89.7] | +8.74 [+6.15, +11.24] |
| lineto | 25 |  65.7% [ 60.4,  70.9] (n=1312) |  72.7% [ 68.0,  77.3] | +4.08 [+2.25, +6.01] |
| sub1 | 25 |  68.8% [ 63.3,  74.1] (n=1312) |  76.5% [ 71.8,  80.7] | +5.15 [+3.04, +7.27] |
| sub4 | 25 |  79.0% [ 73.1,  84.3] (n=1312) |  86.7% [ 83.3,  89.9] | +8.40 [+5.84, +10.99] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +33.6 [+24.4, +42.7] | +33.6 [+24.4, +42.6] |
| replace - own | 25 |  +0.8 [ -0.1,  +1.8] |  +0.5 [ -0.3,  +1.2] |
| replace - text | 25 |  -3.3 [ -5.7,  -1.1] |  -3.7 [ -6.1,  -1.7] |
| replace - lineto_m | 25 |  +5.4 [ +3.1,  +8.0] |  +5.7 [ +2.7,  +9.0] |
| replace - fitline | 25 |  +7.2 [ +4.1, +10.6] |  +6.9 [ +3.8, +10.4] |
| replace - lineto | 25 | +21.4 [+16.4, +26.2] | +21.0 [+16.2, +25.8] |
| replace - sub1 | 25 | +18.4 [+14.3, +22.5] | +17.8 [+13.9, +22.0] |
| replace - sub4 | 25 |  +8.2 [ +5.5, +10.9] |  +7.9 [ +5.4, +10.4] |
| replace: recovered share of the per-prompt patch | 25 | +1.03 [+1.00, +1.06] | - |
| moveto - none | 25 | +33.7 [+24.8, +42.6] | +33.9 [+24.7, +42.9] |
| moveto - own | 25 |  +0.9 [ +0.2,  +1.8] |  +0.8 [ +0.1,  +1.5] |
| moveto - text | 25 |  -3.2 [ -5.4,  -1.2] |  -3.4 [ -5.6,  -1.4] |
| moveto - lineto_m | 25 |  +5.5 [ +3.0,  +8.2] |  +6.0 [ +3.0,  +9.3] |
| moveto - fitline | 25 |  +7.3 [ +3.8, +11.2] |  +7.2 [ +4.0, +10.8] |
| moveto - lineto | 25 | +21.5 [+16.4, +26.6] | +21.3 [+16.5, +26.2] |
| moveto - sub1 | 25 | +18.4 [+14.1, +23.0] | +18.1 [+14.0, +22.4] |
| moveto - sub4 | 25 |  +8.2 [ +5.4, +11.1] |  +8.2 [ +5.5, +10.9] |
| moveto: recovered share of the per-prompt patch | 25 | +1.03 [+1.00, +1.06] | - |
| replace - text: (a) low-return far share | 25 |  +3.3 [ +0.0,  +8.3] |  +3.3 [ +0.0,  +8.3] |
| replace - text: (b) same-side pairs keeping their side | 25 |  -1.5 [ -4.5,  +0.7] |  -1.5 [ -4.1,  +0.4] |
| moveto - text: (a) low-return far share | 25 |  +3.3 [ +0.0, +10.5] |  +2.5 [ +0.0,  +6.4] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  -1.0 [ -3.3,  +1.0] |  -1.4 [ -3.8,  +0.6] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs random (size-matched) | 9 | 87.1% | 57.1% | 53.7% | 0.10 (0.10) | 86.1%, 55.0%, 0.10 |
| moveto vs random (size-matched) | 9 | 87.2% | 57.1% | 53.7% | 0.10 (0.10) | 86.4%, 55.0%, 0.10 |
| replace vs shuffled curve | 9 | 87.1% | 66.5% | 55.1% | 0.10 (0.10) | 86.1%, 65.6%, 0.10 |
| moveto vs shuffled curve | 9 | 87.2% | 66.5% | 55.1% | 0.10 (0.10) | 86.4%, 65.6%, 0.10 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  90.6% [ 83.6,  96.2] (n=556) |  86.0% [ 76.1,  94.6] (n=586) |
| moveto |  89.7% [ 82.3,  95.7] (n=556) |  86.5% [ 76.4,  95.0] (n=586) |
| own |  89.2% [ 82.0,  95.1] (n=556) |  85.8% [ 75.6,  94.5] (n=586) |
| text |  95.1% [ 90.2,  99.0] (n=556) |  87.5% [ 77.9,  95.5] (n=586) |
| lineto_m |  79.9% [ 66.7,  88.8] (n=556) |  86.0% [ 76.0,  94.3] (n=586) |
| fitline |  78.1% [ 67.7,  86.1] (n=556) |  85.8% [ 75.8,  94.7] (n=586) |
| none |  23.0% [  8.9,  39.6] (n=556) |  82.3% [ 71.4,  92.2] (n=586) |
| randto0 |  22.1% [  6.0,  39.7] (n=556) |  89.9% [ 81.7,  96.7] (n=586) |
| shufto0 |  54.3% [ 40.5,  67.3] (n=556) |  77.3% [ 67.6,  85.7] (n=586) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  94.4% [ 86.2,  99.7] (n=376) |  82.8% [ 66.5,  94.1] (n=180) |
| moveto |  93.4% [ 84.7,  99.4] (n=376) |  82.2% [ 65.7,  93.3] (n=180) |
| own |  93.4% [ 85.2,  99.1] (n=376) |  80.6% [ 63.6,  92.3] (n=180) |
| text |  93.6% [ 85.8,  99.3] (n=376) |  98.3% [ 96.2, 100.0] (n=180) |
| lineto_m |  89.4% [ 78.6,  97.1] (n=376) |  60.0% [ 27.1,  79.9] (n=180) |
| fitline |  87.8% [ 80.1,  94.3] (n=376) |  57.8% [ 28.4,  76.9] (n=180) |
| none |  18.1% [  2.2,  38.2] (n=376) |  33.3% [  8.1,  58.3] (n=180) |
| randto0 |  22.6% [  2.9,  47.3] (n=376) |  21.1% [  0.0,  50.0] (n=180) |
| shufto0 |  55.1% [ 35.5,  73.4] (n=376) |  52.8% [ 31.6,  70.4] (n=180) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  87.3% [ 80.3,  93.2] |  86.9% [ 79.7,  93.2] |
| moveto |  88.3% [ 81.5,  93.8] |  86.1% [ 79.2,  92.2] |
| own |  87.0% [ 79.9,  92.9] |  85.5% [ 78.2,  91.8] |
| text |  90.7% [ 84.0,  96.0] |  90.1% [ 84.0,  95.7] |
| lineto_m |  83.1% [ 76.3,  88.9] |  80.3% [ 72.1,  87.4] |
| fitline |  80.8% [ 73.2,  87.0] |  79.0% [ 71.4,  85.7] |
| none |  52.6% [ 45.4,  60.6] |  54.4% [ 46.6,  61.9] |
| randto0 |  56.4% [ 48.8,  64.2] |  57.8% [ 50.1,  65.9] |
| shufto0 |  66.0% [ 58.9,  72.2] |  66.9% [ 60.4,  72.6] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  78.3% [ 68.7,  86.9] (n=548) |  93.5% [ 88.9,  97.6] (n=764) |
| moveto |  79.0% [ 69.2,  87.7] (n=548) |  93.1% [ 88.3,  97.6] (n=764) |
| own |  77.0% [ 66.9,  86.3] (n=548) |  92.9% [ 88.3,  97.3] (n=764) |
| text |  85.6% [ 75.7,  93.7] (n=548) |  93.8% [ 89.3,  98.2] (n=764) |
| lineto_m |  71.0% [ 61.4,  80.1] (n=548) |  89.4% [ 84.4,  94.1] (n=764) |
| fitline |  69.5% [ 59.4,  79.1] (n=548) |  87.3% [ 82.7,  91.9] (n=764) |
| none |  62.0% [ 53.3,  70.9] (n=548) |  47.4% [ 38.0,  56.5] (n=764) |
| randto0 |  64.2% [ 53.9,  73.2] (n=548) |  52.0% [ 41.2,  62.4] (n=764) |
| shufto0 |  66.1% [ 58.8,  73.3] (n=548) |  66.8% [ 57.2,  74.5] (n=764) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |   6.7% [  0.0,  16.7] (n=120) |  85.9% [ 76.6,  93.6] (n=804) |
| moveto |   6.7% [  0.0,  19.0] (n=120) |  85.7% [ 76.2,  93.4] (n=804) |
| own |   5.8% [  0.0,  16.4] (n=120) |  85.1% [ 75.2,  93.0] (n=804) |
| text |   3.3% [  0.0,   8.9] (n=120) |  85.8% [ 76.6,  93.3] (n=804) |
| lineto_m |   6.7% [  0.0,  21.1] (n=120) |  84.3% [ 74.8,  92.0] (n=804) |
| fitline |   6.7% [  0.0,  21.1] (n=120) |  82.0% [ 73.7,  89.5] (n=804) |
| none |   3.3% [  0.0,  10.5] (n=120) |  46.1% [ 30.2,  62.6] (n=804) |
| randto0 |   6.7% [  0.0,  21.1] (n=120) |  54.4% [ 38.0,  71.3] (n=804) |
| shufto0 |   5.0% [  0.0,  13.9] (n=120) |  64.7% [ 51.9,  76.0] (n=804) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 1.8% |  86.1% [ 80.3,  91.3] |
| moveto | 1.8% |  86.4% [ 80.8,  91.4] |
| own | 2.1% |  85.6% [ 79.8,  90.9] |
| text | 1.2% |  89.8% [ 84.7,  94.4] |
| lineto_m | 2.4% |  80.3% [ 73.8,  86.4] |
| fitline | 1.4% |  79.1% [ 73.3,  84.5] |
| none | 3.2% |  52.4% [ 46.0,  59.6] |
| randto0 | 3.0% |  55.0% [ 47.8,  62.6] |
| shufto0 | 2.0% |  65.6% [ 59.5,  71.3] |
