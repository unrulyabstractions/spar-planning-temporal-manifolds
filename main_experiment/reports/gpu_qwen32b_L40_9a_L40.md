# Report card: gpu_qwen32b_L40, experiment 9a, layer 40

62 high-return prompts (31 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_exp9a`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 75.0% (l >= 0.1, n=20) vs 28.6% (l <= -0.1, n=28): gap 46.4 points | >= 50 points | FAIL |
| G3 donor patch (L13) | follows the donor on 100.0% (n=25 prompts where donor and prompt read differently) | >= 80% | pass |
| G2 | not found in the run's files | | MISSING |
| G4 | not found in the run's files | | MISSING |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  69.7% [ 63.1,  76.0] (n=1312) |  89.4% [ 84.9,  93.3] | +2.09 [+1.58, +2.63] |
| moveto | 25 |  66.2% [ 60.3,  72.1] (n=1312) |  87.5% [ 82.9,  91.5] | +1.84 [+1.30, +2.37] |
| none | 25 |  48.9% [ 43.9,  54.4] (n=1312) |  69.1% [ 62.3,  75.7] | - |
| own | 25 |  69.3% [ 62.7,  75.7] (n=1312) |  88.9% [ 84.4,  92.7] | +2.10 [+1.56, +2.69] |
| text | 25 |  72.0% [ 66.0,  77.5] (n=1312) | - | +2.34 [+1.79, +2.84] |
| sub4 | 25 |  66.5% [ 60.4,  72.6] (n=1312) |  87.0% [ 82.6,  91.0] | +1.77 [+1.22, +2.35] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +20.8 [+12.9, +28.5] | +23.5 [+14.8, +33.0] |
| replace - own | 25 |  +0.4 [ -0.5,  +1.4] |  +1.1 [ -1.0,  +3.7] |
| replace - text | 25 |  -2.4 [ -6.6,  +2.1] |  -4.9 [ -9.6,  -0.4] |
| replace - sub4 | 25 |  +3.1 [ +0.8,  +5.9] |  +3.5 [ +1.3,  +5.7] |
| replace: recovered share of the per-prompt patch | 25 | +1.02 [+0.98, +1.07] | - |
| moveto - none | 25 | +17.4 [+10.2, +24.1] | +20.0 [+12.5, +28.3] |
| moveto - own | 25 |  -3.0 [ -5.9,  -0.6] |  -2.4 [ -5.2,  +0.4] |
| moveto - text | 25 |  -5.8 [ -9.9,  -2.0] |  -8.4 [-13.2,  -3.8] |
| moveto - sub4 | 25 |  -0.3 [ -1.6,  +1.0] |  +0.0 [ -1.0,  +1.0] |
| moveto: recovered share of the per-prompt patch | 25 | +0.85 [+0.72, +0.97] | - |
| replace - text: (a) low-return far share | 25 |  -5.8 [-12.5,  -0.8] |  -2.5 [ -6.8,  +0.0] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +2.7 [ -1.3,  +8.5] |  +3.2 [ -1.6,  +9.0] |
| moveto - text: (a) low-return far share | 25 |  -5.8 [-12.5,  -0.8] |  -3.3 [ -9.5,  +0.0] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +1.9 [ -2.4,  +7.5] |  -0.2 [ -5.2,  +5.5] |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  63.8% [ 54.4,  73.0] (n=556) |  75.9% [ 63.5,  88.0] (n=586) |
| moveto |  59.2% [ 49.8,  68.7] (n=556) |  75.1% [ 62.9,  87.0] (n=586) |
| own |  63.1% [ 53.5,  72.8] (n=556) |  75.8% [ 63.6,  87.5] (n=586) |
| text |  69.8% [ 61.3,  79.0] (n=556) |  73.2% [ 61.4,  84.7] (n=586) |
| none |  25.9% [ 15.1,  36.6] (n=556) |  70.3% [ 57.1,  83.0] (n=586) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  64.4% [ 51.2,  77.9] (n=376) |  62.8% [ 48.4,  72.0] (n=180) |
| moveto |  62.8% [ 50.6,  75.7] (n=376) |  51.7% [ 38.2,  63.6] (n=180) |
| own |  65.2% [ 51.5,  79.2] (n=376) |  58.9% [ 46.2,  68.6] (n=180) |
| text |  63.0% [ 52.2,  74.8] (n=376) |  83.9% [ 73.6,  90.5] (n=180) |
| none |  29.5% [ 16.2,  42.6] (n=376) |  18.3% [  5.1,  39.0] (n=180) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  83.4% [ 76.4,  89.6] |  55.9% [ 46.2,  66.0] |
| moveto |  78.7% [ 71.2,  85.6] |  53.8% [ 44.2,  63.5] |
| own |  82.6% [ 75.5,  88.8] |  55.9% [ 46.1,  66.0] |
| text |  88.3% [ 81.5,  93.7] |  55.8% [ 46.8,  64.8] |
| none |  49.2% [ 42.2,  57.3] |  48.5% [ 41.2,  55.9] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  63.7% [ 51.5,  75.2] (n=548) |  74.0% [ 67.6,  80.8] (n=764) |
| moveto |  59.9% [ 48.3,  70.6] (n=548) |  70.8% [ 65.3,  76.6] (n=764) |
| own |  62.4% [ 50.4,  74.0] (n=548) |  74.2% [ 67.6,  81.2] (n=764) |
| text |  70.4% [ 58.0,  82.0] (n=548) |  73.2% [ 68.1,  78.3] (n=764) |
| none |  52.2% [ 41.8,  63.3] (n=548) |  46.5% [ 41.3,  51.1] (n=764) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |   6.7% [  0.0,  16.7] (n=120) |  65.3% [ 54.7,  75.9] (n=804) |
| moveto |   6.7% [  0.0,  16.7] (n=120) |  62.9% [ 53.2,  73.1] (n=804) |
| own |   6.7% [  0.0,  16.7] (n=120) |  66.0% [ 55.4,  76.6] (n=804) |
| text |  12.5% [  1.7,  26.7] (n=120) |  62.3% [ 53.1,  71.3] (n=804) |
| none |   3.3% [  0.0,  10.5] (n=120) |  50.4% [ 37.9,  62.9] (n=804) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 11.8% |  62.1% [ 56.2,  67.8] |
| moveto | 12.8% |  58.6% [ 53.0,  63.9] |
| own | 12.8% |  61.0% [ 54.7,  67.1] |
| text | 8.8% |  67.0% [ 61.6,  72.0] |
| none | 19.5% |  38.6% [ 31.4,  46.5] |
