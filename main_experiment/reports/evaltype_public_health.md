# Report card: public_health, experiment m1, layer 20

95 high-return prompts (69 pairs); counted (prompt, target) pairs have |effective l| >= 0.2; unedited readout `unsteered:meta_expm1`; 95% intervals from 2000 bootstrap draws over prompt pairs.

## Validity gates (RULES_DRAFT.md section 1)

| gate | value | rule | verdict |
|---|---|---|---|
| G1 behaviour | far share 71.6% (l >= 0.1, n=74) vs 0.0% (l <= -0.1, n=16): gap 71.6 points | >= 50 points | pass |
| G2 readout = choice | replace 304/305 agree (99.7%), 305/305 parsed (100.0%); text 297/305 agree (97.4%), 305/305 parsed (100.0%); unsteered 61/61 agree (100.0%), 61/61 parsed (100.0%); 61 prompts | >= 60 prompts; each of unsteered, text, replace: >= 95% agree, >= 90% parse (OPEN-4) | pass |
| G3 | not found in the run's files | | MISSING |
| G4 fitting data | 471 centroid prompts from `../prompt_bank/data/t0_s0`; 0 left out (same text as a test prompt apart from the horizon) | none of the test prompts' text used | see meta |

## Arms

| arm | targets | follows target | agrees with text rewrite | logit toward target |
|---|---|---|---|---|
| replace | 25 |  73.3% [ 64.5,  81.5] (n=2205) |  83.0% [ 77.8,  88.4] | +2.24 [+0.76, +3.85] |
| moveto | 25 |  71.4% [ 62.8,  79.4] (n=2205) |  85.8% [ 81.5,  90.0] | +1.79 [+1.05, +2.69] |
| none | 25 |  64.8% [ 54.7,  74.1] (n=2205) |  81.1% [ 75.7,  86.3] | - |
| own | 25 |  70.0% [ 61.9,  77.8] (n=2205) |  88.8% [ 85.4,  92.2] | +1.65 [+0.66, +2.76] |
| text | 25 |  69.5% [ 61.6,  77.3] (n=2205) | - | +2.05 [+0.75, +3.36] |
| lineto_m | 25 |  74.5% [ 66.3,  81.8] (n=2205) |  84.2% [ 79.9,  88.8] | +2.67 [+1.74, +3.72] |
| fitline | 25 |  73.0% [ 64.0,  81.1] (n=2205) |  82.0% [ 76.7,  87.4] | +1.97 [+0.59, +3.50] |
| lineto | 25 |  70.4% [ 61.7,  78.5] (n=2205) |  83.9% [ 79.7,  88.4] | +1.39 [+0.83, +2.03] |
| sub1 | 25 |  69.0% [ 60.2,  77.4] (n=2205) |  83.6% [ 79.4,  88.2] | +1.08 [+0.59, +1.64] |
| sub4 | 25 |  69.6% [ 60.9,  77.9] (n=2205) |  84.6% [ 80.2,  89.2] | +1.28 [+0.67, +2.02] |

## Paired differences (points of follows, same targets)

| comparison | targets | difference | near-ties (\|y\| < 1) as misses |
|---|---|---|---|
| replace - none | 25 |  +8.5 [ +0.8, +16.8] |  +7.6 [ -0.6, +16.2] |
| replace - own | 25 |  +3.3 [ -1.7,  +8.4] |  +3.1 [ -2.0,  +8.5] |
| replace - text | 25 |  +3.8 [ -1.6,  +9.5] |  +4.1 [ -1.5, +10.0] |
| replace - lineto_m | 25 |  -1.2 [ -7.0,  +4.2] |  -1.4 [ -7.2,  +4.1] |
| replace - fitline | 25 |  +0.3 [ -1.2,  +2.0] |  +0.7 [ -0.6,  +2.3] |
| replace - lineto | 25 |  +2.9 [ -3.7,  +9.6] |  +2.4 [ -4.4,  +9.4] |
| replace - sub1 | 25 |  +4.3 [ -2.3, +10.7] |  +3.9 [ -2.6, +10.6] |
| replace - sub4 | 25 |  +3.7 [ -2.6, +10.0] |  +3.4 [ -3.2,  +9.9] |
| replace: recovered share of the per-prompt patch | 25 | +1.62 [+0.53, +3.77] | - |
| moveto - none | 25 |  +6.7 [ +2.6, +10.9] |  +6.2 [ +2.1, +10.5] |
| moveto - own | 25 |  +1.4 [ -1.5,  +4.2] |  +1.7 [ -1.4,  +4.9] |
| moveto - text | 25 |  +1.9 [ -2.4,  +6.3] |  +2.7 [ -1.7,  +7.2] |
| moveto - lineto_m | 25 |  -3.1 [ -6.4,  +0.2] |  -2.8 [ -6.3,  +0.7] |
| moveto - fitline | 25 |  -1.6 [ -7.6,  +4.5] |  -0.7 [ -6.5,  +5.5] |
| moveto - lineto | 25 |  +1.0 [ -0.9,  +3.2] |  +1.0 [ -0.9,  +3.2] |
| moveto - sub1 | 25 |  +2.4 [ +0.5,  +4.5] |  +2.5 [ +0.6,  +4.6] |
| moveto - sub4 | 25 |  +1.9 [ +0.5,  +3.4] |  +2.0 [ +0.8,  +3.4] |
| moveto: recovered share of the per-prompt patch | 25 | +1.27 [+0.80, +3.86] | - |
| replace - text: (a) low-return far share | 25 |  +3.2 [ -2.5, +10.5] |  +1.8 [ -3.8,  +8.8] |
| replace - text: (b) same-side pairs keeping their side | 25 |  +3.3 [ -3.1,  +9.9] |  +3.5 [ -3.1, +10.6] |
| moveto - text: (a) low-return far share | 25 |  +1.8 [ -2.7,  +6.4] |  +0.5 [ -3.5,  +4.6] |
| moveto - text: (b) same-side pairs keeping their side | 25 |  +5.6 [ +1.5,  +9.8] |  +6.4 [ +1.9, +11.1] |

## Null ranks (follows)

| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |
|---|---|---|---|---|---|---|
| replace vs random (size-matched) | 19 | 73.3% | 72.4% | 67.7% | 0.05 (0.05) | 72.3%, 71.7%, 0.05 |
| moveto vs random (size-matched) | 19 | 71.4% | 72.4% | 67.7% | 0.10 (0.05) | 70.9%, 71.7%, 0.10 |
| replace vs shuffled curve | 19 | 73.3% | 69.8% | 66.7% | 0.05 (0.05) | 72.3%, 69.2%, 0.05 |
| moveto vs shuffled curve | 19 | 71.4% | 69.8% | 66.7% | 0.05 (0.05) | 70.9%, 69.2%, 0.05 |
| replace vs random (replace-sized) | 19 | 73.3% | 73.8% | 69.2% | 0.10 (0.05) | 72.3%, 73.4%, 0.10 |
| moveto vs random (replace-sized) | 19 | 71.4% | 73.8% | 69.2% | 0.15 (0.05) | 70.9%, 73.4%, 0.15 |
| replace vs shuffled curve (replace form) | 19 | 73.3% | 70.8% | 68.7% | 0.05 (0.05) | 72.3%, 69.7%, 0.05 |
| moveto vs shuffled curve (replace form) | 19 | 71.4% | 70.8% | 68.7% | 0.05 (0.05) | 70.9%, 69.7%, 0.05 |

## Confound splits

### crossing / same-side

| arm | crossing pairs that follow | same-side pairs that keep their side |
|---|---|---|
| replace |  53.6% [ 38.1,  70.0] (n=280) |  76.2% [ 65.8,  85.7] (n=1841) |
| moveto |  39.6% [ 23.2,  58.2] (n=280) |  78.5% [ 68.9,  87.4] (n=1841) |
| own |  39.6% [ 24.2,  56.9] (n=280) |  75.4% [ 66.0,  84.3] (n=1841) |
| text |  50.7% [ 35.4,  68.6] (n=280) |  72.9% [ 63.7,  82.1] (n=1841) |
| lineto_m |  36.8% [ 20.9,  54.5] (n=280) |  81.9% [ 72.6,  90.0] (n=1841) |
| fitline |  50.4% [ 34.1,  66.8] (n=280) |  76.9% [ 66.2,  86.5] (n=1841) |
| none |  13.6% [  3.4,  29.5] (n=280) |  74.5% [ 62.8,  85.2] (n=1841) |
| randto0 |  15.7% [  4.5,  29.0] (n=280) |  83.2% [ 73.0,  92.0] (n=1841) |
| shufto0 |  31.4% [ 17.5,  47.7] (n=280) |  77.7% [ 68.4,  86.2] (n=1841) |
| randrep0 |  20.7% [  6.9,  36.8] (n=280) |  83.7% [ 73.6,  92.8] (n=1841) |
| shufrep0 |  40.7% [ 29.2,  53.9] (n=280) |  74.8% [ 64.8,  83.9] (n=1841) |

### crossing direction (toward far / toward near)

| arm | target makes far fit (answer should become far) | target makes far miss (answer should become near) |
|---|---|---|
| replace |  47.8% [ 28.4,  69.1] (n=201) |  68.4% [ 44.4,  83.5] (n=79) |
| moveto |  30.8% [ 10.2,  54.7] (n=201) |  62.0% [ 39.1,  80.8] (n=79) |
| own |  30.3% [ 10.7,  52.5] (n=201) |  63.3% [ 41.9,  80.0] (n=79) |
| text |  38.8% [ 20.3,  58.8] (n=201) |  81.0% [ 64.6,  91.9] (n=79) |
| lineto_m |  31.3% [ 12.2,  52.0] (n=201) |  50.6% [ 19.4,  80.7] (n=79) |
| fitline |  48.8% [ 29.3,  70.0] (n=201) |  54.4% [ 25.6,  80.9] (n=79) |
| none |   0.0% [  0.0,   0.0] (n=201) |  48.1% [ 17.5,  78.2] (n=79) |
| randto0 |  10.0% [  0.0,  24.0] (n=201) |  30.4% [  5.6,  62.5] (n=79) |
| shufto0 |  24.4% [  7.8,  42.8] (n=201) |  49.4% [ 20.0,  77.4] (n=79) |
| randrep0 |  16.4% [  0.0,  36.1] (n=201) |  31.6% [  6.9,  63.8] (n=79) |
| shufrep0 |  34.8% [ 20.2,  50.4] (n=201) |  55.7% [ 37.8,  75.5] (n=79) |

### option order (near first / far first)

| arm | near listed first | far listed first |
|---|---|---|
| replace |  62.5% [ 49.1,  74.7] |  80.4% [ 71.8,  88.3] |
| moveto |  66.7% [ 54.3,  77.9] |  74.5% [ 65.7,  82.7] |
| own |  64.8% [ 52.4,  75.7] |  73.5% [ 65.1,  81.6] |
| text |  59.3% [ 47.3,  70.6] |  76.3% [ 68.1,  84.0] |
| lineto_m |  66.9% [ 55.2,  77.4] |  79.5% [ 72.1,  86.3] |
| fitline |  61.7% [ 48.0,  74.2] |  80.5% [ 71.8,  88.0] |
| none |  63.8% [ 50.8,  75.9] |  65.4% [ 54.8,  75.6] |
| randto0 |  66.0% [ 53.2,  77.7] |  76.6% [ 68.6,  84.4] |
| shufto0 |  65.0% [ 53.3,  75.7] |  73.0% [ 64.5,  80.9] |
| randrep0 |  66.8% [ 53.8,  78.6] |  78.4% [ 70.0,  86.1] |
| shufrep0 |  60.9% [ 48.1,  72.2] |  75.7% [ 67.1,  83.2] |

### regime

| arm | both | near_only | none |
|---|---|---|---|
| replace |  77.5% [ 67.3,  87.0] (n=1544) |  60.5% [ 42.2,  76.8] (n=532) |  75.2% [ 46.0, 100.0] (n=129) |
| moveto |  84.3% [ 75.3,  91.9] (n=1544) |  39.7% [ 25.7,  53.7] (n=532) |  48.1% [ 28.6,  75.0] (n=129) |
| own |  80.6% [ 71.0,  88.4] (n=1544) |  44.7% [ 29.9,  60.1] (n=532) |  48.1% [ 31.8,  65.9] (n=129) |
| text |  78.6% [ 69.6,  86.6] (n=1544) |  46.2% [ 30.9,  62.3] (n=532) |  57.4% [ 35.1,  77.3] (n=129) |
| lineto_m |  86.1% [ 77.7,  93.0] (n=1544) |  47.0% [ 32.8,  59.4] (n=532) |  48.8% [ 33.1,  61.5] (n=129) |
| fitline |  77.8% [ 67.4,  87.2] (n=1544) |  58.8% [ 41.2,  75.3] (n=532) |  74.4% [ 44.6,  96.9] (n=129) |
| none |  81.3% [ 70.8,  90.5] (n=1544) |  22.9% [ 13.1,  32.9] (n=532) |  39.5% [ 28.6,  50.0] (n=129) |
| randto0 |  87.0% [ 77.8,  94.3] (n=1544) |  38.2% [ 26.3,  50.0] (n=532) |  39.5% [ 28.6,  50.0] (n=129) |
| shufto0 |  83.3% [ 74.7,  90.7] (n=1544) |  37.2% [ 26.3,  47.2] (n=532) |  42.6% [ 28.6,  56.9] (n=129) |
| randrep0 |  87.8% [ 78.6,  95.2] (n=1544) |  41.5% [ 29.0,  53.9] (n=532) |  39.5% [ 28.6,  50.0] (n=129) |
| shufrep0 |  77.7% [ 67.6,  86.5] (n=1544) |  51.5% [ 36.2,  66.1] (n=532) |  51.2% [ 34.4,  64.2] (n=129) |

### far share when the target says far fits (low-return / high-return)

| arm | low-return prompts (should stay low) | high-return prompts |
|---|---|---|
| replace |  54.6% [ 40.7,  68.5] (n=218) |  71.4% [ 61.2,  80.8] (n=1963) |
| moveto |  53.2% [ 39.4,  67.4] (n=218) |  69.4% [ 58.8,  78.7] (n=1963) |
| own |  47.2% [ 33.9,  61.1] (n=218) |  67.9% [ 58.0,  77.0] (n=1963) |
| text |  51.4% [ 37.9,  65.0] (n=218) |  66.6% [ 57.4,  75.6] (n=1963) |
| lineto_m |  46.3% [ 32.5,  60.0] (n=218) |  74.1% [ 64.1,  82.7] (n=1963) |
| fitline |  49.1% [ 34.0,  63.6] (n=218) |  72.4% [ 61.9,  81.8] (n=1963) |
| none |   1.8% [  0.0,   6.5] (n=218) |  62.5% [ 50.4,  73.7] (n=1963) |
| randto0 |   0.0% [  0.0,   0.0] (n=218) |  71.8% [ 61.1,  81.5] (n=1963) |
| shufto0 |  24.8% [ 14.8,  35.6] (n=218) |  69.2% [ 58.8,  78.3] (n=1963) |
| randrep0 |   0.0% [  0.0,   0.0] (n=218) |  74.0% [ 63.2,  83.2] (n=1963) |
| shufrep0 |  25.7% [ 15.5,  36.4] (n=218) |  70.2% [ 60.2,  79.2] (n=1963) |

### near-ties (|y| < 1 logit)

| arm | share of pairs | follows, near-ties counted as misses |
|---|---|---|
| replace | 2.1% |  72.3% [ 63.5,  80.8] |
| moveto | 1.1% |  70.9% [ 62.5,  78.9] |
| own | 1.9% |  69.2% [ 61.2,  77.0] |
| text | 2.2% |  68.2% [ 60.3,  76.1] |
| lineto_m | 1.2% |  73.7% [ 65.6,  81.1] |
| fitline | 2.1% |  71.7% [ 62.7,  79.8] |
| none | 1.0% |  64.7% [ 54.7,  74.1] |
| randto0 | 1.3% |  71.7% [ 62.9,  79.9] |
| shufto0 | 1.3% |  69.2% [ 60.8,  77.1] |
| randrep0 | 1.0% |  73.4% [ 64.6,  81.3] |
| shufrep0 | 2.0% |  68.9% [ 60.3,  76.9] |
