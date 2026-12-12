# Report card: Qwen3-8B, experiment pk, layer 12

140 high-return prompts (70 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_exppk`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 70.4% (l >= 0.1, n=54) vs 40.0% (l <= -0.1, n=50): gap 30.4 points | >= 50 points | FAIL |
| G2 | not found in the run's files | | MISSING |
| G3 | not found in the run's files | | MISSING |
| G4 fitting data | 464 centroid prompts from `/workspace/SPAR/spar-planning-temporal-manifolds/prompt_bank/data/t0_s0`; 7 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  76.9% [ 73.3,  80.2] (n=2968) |  91.6% [ 89.9,  93.3] | +3.50 [+3.04, +3.95] |
| moveto | 25 |  75.7% [ 72.0,  79.2] (n=2968) |  90.1% [ 87.9,  92.3] | +3.33 [+2.86, +3.78] |
| none | 25 |  54.4% [ 51.4,  57.4] (n=2968) |  71.2% [ 66.9,  75.6] | - |
| own | 25 |  76.4% [ 73.0,  79.6] (n=2968) |  91.6% [ 89.6,  93.5] | +3.51 [+3.04, +3.97] |
| text | 25 |  80.0% [ 76.6,  83.2] (n=2968) | - | +4.37 [+3.74, +5.00] |
| sub4 | 25 |  71.8% [ 68.4,  75.0] (n=2968) |  87.0% [ 84.3,  89.5] | +2.98 [+2.52, +3.44] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 | +22.5 [+18.3, +26.8] | +22.4 [+17.3, +27.2] |
| replace - own | 25 |  +0.5 [ -0.3,  +1.4] |  +0.2 [ -0.5,  +0.9] |
| replace - text | 25 |  -3.1 [ -5.0,  -1.3] |  -3.8 [ -5.6,  -2.3] |
| replace - sub4 | 25 |  +5.1 [ +3.5,  +6.9] |  +4.1 [ +2.7,  +5.8] |
| replace: recovered share of the per-prompt patch | 25 | +1.02 [+0.98, +1.06] | - |
| moveto - none | 25 | +21.4 [+17.2, +25.7] | +21.5 [+16.5, +26.4] |
| moveto - own | 25 |  -0.6 [ -1.8,  +0.4] |  -0.7 [ -1.9,  +0.5] |
| moveto - text | 25 |  -4.3 [ -6.7,  -2.1] |  -4.7 [ -7.1,  -2.5] |
| moveto - sub4 | 25 |  +3.9 [ +2.7,  +5.3] |  +3.3 [ +2.1,  +4.5] |
| moveto: recovered share of the per-prompt patch | 25 | +0.97 [+0.92, +1.02] | - |
| replace - text: (a) low-return far share | 25 |  -3.4 [ -8.0,  +1.2] |  -2.4 [ -7.2,  +2.5] |
| replace - text: (b) same-side pairs keeping their side | 25 |  -0.4 [ -2.3,  +1.5] |  -0.7 [ -3.1,  +1.8] |
| moveto - text: (a) low-return far share | 25 |  -1.9 [ -5.8,  +1.8] |  -1.0 [ -3.7,  +2.2] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  -0.4 [ -2.6,  +1.7] |  -0.2 [ -2.7,  +2.3] |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  71.8% [ 65.2,  78.3] (n=1276) |  80.3% [ 74.9,  85.4] (n=1356) |
| moveto |  70.3% [ 63.5,  76.7] (n=1276) |  80.2% [ 74.6,  85.3] (n=1356) |
| own |  71.2% [ 64.2,  77.8] (n=1276) |  79.9% [ 74.4,  84.9] (n=1356) |
| text |  77.0% [ 70.3,  83.3] (n=1276) |  80.7% [ 75.6,  85.5] (n=1356) |
| none |  37.9% [ 31.2,  43.8] (n=1276) |  68.6% [ 60.8,  76.3] (n=1356) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  67.9% [ 58.6,  78.0] (n=680) |  76.2% [ 66.6,  83.5] (n=596) |
| moveto |  68.1% [ 58.6,  78.1] (n=680) |  72.8% [ 62.7,  80.6] (n=596) |
| own |  68.4% [ 58.7,  78.5] (n=680) |  74.5% [ 63.6,  82.7] (n=596) |
| text |  66.8% [ 57.4,  76.5] (n=680) |  88.6% [ 83.3,  92.6] (n=596) |
| none |  43.8% [ 34.3,  52.1] (n=680) |  31.0% [ 21.7,  39.3] (n=596) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  69.9% [ 63.8,  75.7] |  83.9% [ 81.2,  86.6] |
| moveto |  69.0% [ 63.0,  74.8] |  82.5% [ 79.1,  85.7] |
| own |  69.3% [ 63.3,  74.9] |  83.4% [ 80.4,  86.3] |
| text |  71.4% [ 65.8,  77.1] |  88.6% [ 85.9,  91.0] |
| none |  53.2% [ 48.5,  57.6] |  55.5% [ 50.9,  60.1] |

### regime

| arm | both | near_only |
|---|---|---|
| replace |  78.1% [ 73.1,  82.6] (n=1564) |  75.5% [ 70.2,  80.9] (n=1404) |
| moveto |  75.9% [ 70.5,  80.8] (n=1564) |  75.6% [ 70.0,  81.0] (n=1404) |
| own |  76.9% [ 72.1,  81.3] (n=1564) |  75.8% [ 70.3,  81.1] (n=1404) |
| text |  83.4% [ 78.7,  87.3] (n=1564) |  76.3% [ 71.4,  81.0] (n=1404) |
| none |  57.6% [ 53.1,  62.2] (n=1564) |  50.8% [ 47.5,  54.2] (n=1404) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  24.0% [ 14.7,  33.6] (n=208) |  76.5% [ 70.4,  82.5] (n=1630) |
| moveto |  25.5% [ 15.9,  35.0] (n=208) |  76.3% [ 70.2,  82.3] (n=1630) |
| own |  25.0% [ 15.6,  34.5] (n=208) |  76.2% [ 70.0,  82.2] (n=1630) |
| text |  27.4% [ 19.4,  36.0] (n=208) |  74.8% [ 68.8,  80.7] (n=1630) |
| none |  16.3% [  6.2,  28.2] (n=208) |  65.5% [ 57.7,  72.7] (n=1630) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 8.0% |  72.1% [ 69.0,  75.1] |
| moveto | 7.8% |  71.3% [ 67.9,  74.5] |
| own | 7.2% |  71.9% [ 68.8,  74.9] |
| text | 7.1% |  75.9% [ 72.9,  78.9] |
| none | 9.4% |  49.8% [ 45.7,  53.8] |
