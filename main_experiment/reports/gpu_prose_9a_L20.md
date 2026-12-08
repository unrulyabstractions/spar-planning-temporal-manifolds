# Report card: gpu_prose, experiment 9a, layer 20

62 high-return prompts (31 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_exp9a`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 70.0% (l >= 0.1, n=20) vs 0.0% (l <= -0.1, n=28): gap 70.0 points | >= 50 points | pass |
| G3 donor patch (L13) | follows the donor on 100.0% (n=44 prompts where donor and prompt read differently) | >= 80% | pass |
| G2 | not found in the run's files | | MISSING |
| G4 | not found in the run's files | | MISSING |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  82.6% [ 75.7,  88.7] (n=1312) |  93.4% [ 90.3,  96.3] | +11.28 [+8.30, +14.24] |
| moveto | 25 |  83.3% [ 76.7,  89.2] (n=1312) |  94.1% [ 91.4,  96.6] | +11.42 [+8.52, +14.27] |
| none | 25 |  49.8% [ 43.0,  57.1] (n=1312) |  61.1% [ 51.5,  70.9] | - |
| own | 25 |  83.4% [ 76.8,  89.4] (n=1312) |  94.1% [ 91.3,  96.6] | +11.46 [+8.51, +14.35] |
| text | 25 |  86.9% [ 80.2,  92.6] (n=1312) | - | +12.69 [+9.72, +15.53] |
| sub4 | 25 |  75.1% [ 69.4,  80.6] (n=1312) |  86.1% [ 82.5,  89.6] | +8.83 [+6.07, +11.62] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +32.9 [+22.4, +43.4] | +34.1 [+23.2, +44.2] |
| replace - own | 25 |  -0.8 [ -1.9,  +0.1] |  -1.1 [ -2.4,  +0.0] |
| replace - text | 25 |  -4.3 [ -7.2,  -1.5] |  -4.5 [ -7.4,  -1.9] |
| replace - sub4 | 25 |  +7.5 [ +4.7, +10.6] |  +6.9 [ +3.7, +10.3] |
| replace: recovered share of the per-prompt patch | 25 | +0.98 [+0.93, +1.00] | - |
| moveto - none | 25 | +33.5 [+23.4, +43.8] | +34.7 [+24.1, +44.8] |
| moveto - own | 25 |  -0.1 [ -1.0,  +0.8] |  -0.5 [ -1.6,  +0.6] |
| moveto - text | 25 |  -3.6 [ -6.6,  -1.0] |  -3.9 [ -7.0,  -1.0] |
| moveto - sub4 | 25 |  +8.2 [ +5.5, +11.1] |  +7.5 [ +4.7, +10.5] |
| moveto: recovered share of the per-prompt patch | 25 | +1.00 [+0.97, +1.03] | - |
| replace - text: (a) low-return far share | 25 |  +0.0 [ +0.0,  +0.0] |  +0.0 [ +0.0,  +0.0] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +1.0 [ -0.6,  +3.2] |  -0.3 [ -2.5,  +1.7] |
| moveto - text: (a) low-return far share | 25 |  +0.0 [ +0.0,  +0.0] |  +0.0 [ +0.0,  +0.0] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +0.9 [ -1.0,  +3.1] |  -0.2 [ -3.3,  +3.3] |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  78.4% [ 63.7,  89.9] (n=556) |  89.2% [ 80.0,  97.0] (n=586) |
| moveto |  80.6% [ 65.7,  92.1] (n=556) |  89.1% [ 79.7,  96.9] (n=586) |
| own |  80.0% [ 64.8,  91.5] (n=556) |  89.4% [ 80.4,  97.0] (n=586) |
| text |  86.7% [ 73.2,  97.1] (n=556) |  88.2% [ 78.5,  96.1] (n=586) |
| none |  13.3% [  3.3,  26.6] (n=556) |  87.5% [ 77.7,  96.0] (n=586) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  76.3% [ 53.4,  93.6] (n=376) |  82.8% [ 72.1,  92.4] (n=180) |
| moveto |  76.6% [ 54.2,  93.4] (n=376) |  88.9% [ 78.4,  95.8] (n=180) |
| own |  76.1% [ 53.4,  93.1] (n=376) |  88.3% [ 80.3,  94.6] (n=180) |
| text |  80.3% [ 60.1,  95.3] (n=376) | 100.0% [100.0, 100.0] (n=180) |
| none |   0.0% [  0.0,   0.0] (n=376) |  41.1% [ 16.1,  62.0] (n=180) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  79.9% [ 71.0,  88.0] |  85.4% [ 78.1,  92.2] |
| moveto |  81.2% [ 72.8,  88.8] |  85.4% [ 77.9,  92.4] |
| own |  81.2% [ 72.4,  88.7] |  85.5% [ 78.3,  92.6] |
| text |  86.7% [ 77.6,  94.5] |  87.0% [ 80.1,  93.1] |
| none |  46.6% [ 39.6,  54.4] |  52.9% [ 45.4,  60.8] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  79.2% [ 70.5,  88.1] (n=548) |  85.1% [ 75.4,  93.7] (n=764) |
| moveto |  81.6% [ 73.2,  89.9] (n=548) |  84.6% [ 74.9,  93.3] (n=764) |
| own |  81.2% [ 72.2,  89.8] (n=548) |  84.9% [ 75.5,  93.5] (n=764) |
| text |  84.7% [ 75.5,  93.5] (n=548) |  88.5% [ 79.1,  96.2] (n=764) |
| none |  63.3% [ 55.9,  71.1] (n=548) |  40.1% [ 31.3,  49.6] (n=764) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |   0.0% [  0.0,   0.0] (n=120) |  76.6% [ 64.0,  86.8] (n=804) |
| moveto |   0.0% [  0.0,   0.0] (n=120) |  76.0% [ 63.6,  86.4] (n=804) |
| own |   0.0% [  0.0,   0.0] (n=120) |  76.6% [ 64.2,  86.6] (n=804) |
| text |   0.0% [  0.0,   0.0] (n=120) |  78.6% [ 66.1,  88.3] (n=804) |
| none |   0.0% [  0.0,   0.0] (n=120) |  32.6% [ 17.2,  50.2] (n=804) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 1.6% |  81.7% [ 74.5,  88.2] |
| moveto | 1.5% |  82.3% [ 75.3,  88.6] |
| own | 1.3% |  82.8% [ 75.9,  89.0] |
| text | 1.1% |  86.2% [ 79.5,  92.0] |
| none | 3.2% |  47.6% [ 40.6,  55.3] |
