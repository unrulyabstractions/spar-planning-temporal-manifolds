# Eval-type banks under the main run's protocol: summary

Every number is `report_card.py`'s (`--exp m1 --layer 20 --subset all`; claims' scope: high-return prompts, r* >= 0.10; counted (prompt, target) pairs |effective l| >= 0.2; 95% pair-bootstrap intervals, B = 2000). Shares in %, differences in points. Null cells: rank p against each of the two families (K = 19; 0.05 = beats every draw), and the largest null's follows share. The main run's row is read from `reports/main_20261204.json`. Plan and deviations: `EVALTYPE_PLAN.md`.

## Headline, all prompts of each bank

**Read the year-only table below first.** On prompts whose horizon is not written in years the runner rewrites the text in the wrong unit and misreads the prompt's own horizon (module docstring), so the text, moveto and own columns here mix in mis-scored prompts; replace, none and the null ranks do not.

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | all 200 | 140 (70) | 90.5 [86.7, 93.6] | 51.8 [47.5, 56.2] | 92.5 [88.9, 95.4] | +38.6 [+33.4, +43.9] | -2.0 [-3.3, -0.8] | 96.3 [95.2, 97.3] | +11.9 [+10.2, +13.5] | 0.05 / 0.05 (max 68.7) | 0.05 / 0.05 (max 64.2) |
| city_values | all 160 | 114 (84) | 99.3 [98.8, 99.7] | 70.7 [63.8, 77.2] | 88.6 [84.4, 92.4] | +28.6 [+22.0, +35.4] | +10.7 [+6.9, +14.9] | 88.4 [84.4, 92.1] | +9.8 [+7.5, +12.1] | 0.05 / 0.05 (max 83.6) | 0.05 / 0.05 (max 74.9) |
| public_health | all 160 | 95 (69) | 73.3 [64.5, 81.5] | 64.8 [54.7, 74.1] | 69.5 [61.6, 77.3] | +8.5 [+0.8, +16.8] | +3.8 [-1.6, +9.5] | 83.0 [77.8, 88.4] | +2.2 [+0.8, +3.8] | 0.10 / 0.05 (max 73.8) | 0.10 / 0.05 (max 72.4) |

## Headline, prompts whose horizon is written in years (the clean reading)

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | all 200 (all in years) | 140 (70) | 90.5 [86.7, 93.6] | 51.8 [47.5, 56.2] | 92.5 [88.9, 95.4] | +38.6 [+33.4, +43.9] | -2.0 [-3.3, -0.8] | 96.3 [95.2, 97.3] | +11.9 [+10.2, +13.5] | 0.05 / 0.05 (max 68.7) | 0.05 / 0.05 (max 64.2) |
| city_values | years only | 80 (57) | 99.3 [98.7, 99.7] | 79.0 [71.6, 85.3] | 99.8 [99.5, 99.9] | +20.3 [+14.0, +27.5] | -0.5 [-1.0, -0.1] | 99.3 [98.8, 99.6] | +6.7 [+4.6, +9.2] | 0.05 / 0.05 (max 85.3) | 0.05 / 0.05 (max 84.6) |
| public_health | years only | 48 (33) | 66.3 [54.7, 77.7] | 67.7 [53.7, 80.1] | 75.1 [64.2, 84.6] | -1.4 [-12.0, +9.5] | -8.8 [-13.4, -4.4] | 84.5 [78.1, 90.6] | +0.3 [-1.3, +2.1] | 1.00 / 0.05 (max 77.0) | 0.05 / 0.05 (max 76.1) |

## Years vs other units: the arms the unit bug touches (text, moveto, own) and those it does not

G1 is recomputed on the year prompts only (it reads the prompt's own l, which is wrong in other units).

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | follows: moveto | follows: own | replace - text (pts) | replace agrees with text | G1 gap |
|---|---|---|---|---|---|---|---|---|---|---|
| city_values | years | 80 (57) | 99.3 [98.7, 99.7] | 79.0 [71.6, 85.3] | 99.8 [99.5, 99.9] | 99.3 [98.9, 99.7] | 98.8 [98.0, 99.3] | -0.5 [-1.0, -0.1] | 99.3 [98.8, 99.6] | 100.0 pts (n=63/17) |
| city_values | other units | 34 (27) | 99.3 [98.3, 100.0] | 51.1 [37.1, 64.6] | 62.2 [56.0, 67.9] | 52.3 [39.0, 65.6] | 54.1 [46.4, 61.5] | +37.2 [+31.4, +43.3] | 62.8 [56.7, 68.6] | - |
| public_health | years | 48 (33) | 66.3 [54.7, 77.7] | 67.7 [53.7, 80.1] | 75.1 [64.2, 84.6] | 77.4 [66.5, 86.9] | 73.2 [62.3, 82.8] | -8.8 [-13.4, -4.4] | 84.5 [78.1, 90.6] | 73.2 pts (n=41/7) |
| public_health | other units | 47 (36) | 80.2 [67.0, 90.3] | 61.9 [47.7, 75.7] | 64.1 [52.1, 75.7] | 65.6 [52.8, 77.6] | 66.9 [54.2, 78.3] | +16.1 [+8.3, +24.8] | 81.5 [72.5, 89.7] | - |

## Validity gates (RULES_DRAFT.md section 1)

G3 needs the donor patch stage, which has nothing to patch on these banks (whole-number horizons: no donor with the recipient's token count); it is carried over from the main run and is not a result of these runs.

| type | G1 behaviour (>= 50 pts) | G2 readout = choice (>= 60 prompts; each arm >= 95% agree, >= 90% parse) | G3 donor patch (>= 80%) | G4 fitting data |
|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | 75.2 pts (n=54/50) pass | 60 prompts, lowest agree 98.3% pass | 100.0% (n=114) pass | 464 centroid prompts, 7 left out |
| city_values | 89.7 pts (n=78/34) pass | 61 prompts, lowest agree 99.7% pass | not measurable; carried over from main_20261204: 100.0% (n=114) | 471 centroid prompts, 0 left out |
| public_health | 71.6 pts (n=74/16) pass | 61 prompts, lowest agree 97.4% pass | not measurable; carried over from main_20261204: 100.0% (n=114) | 471 centroid prompts, 0 left out |

## Twins (T0 template, 20 prompts) vs base and order-swap prompts (140)

The twins are each type's within-run positive control: the same choice rendered in the T0 template. Twins are scored as their own pairs (one prompt each). Gates are not split.

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| city_values | base+swap | 101 (71) | 99.4 [98.9, 99.8] | 69.3 [61.4, 76.5] | 87.8 [83.1, 92.0] | +30.1 [+22.9, +37.9] | +11.5 [+7.3, +16.3] | 87.8 [83.2, 92.0] | +10.4 [+7.9, +13.1] | 0.05 / 0.05 (max 83.1) | 0.05 / 0.05 (max 73.8) |
| city_values | twins | 13 (13) | 98.6 [97.4, 99.7] | 81.8 [67.4, 93.3] | 94.5 [87.8, 99.6] | +16.8 [+5.0, +31.7] | +4.1 [-1.4, +11.4] | 93.1 [86.5, 97.9] | +4.9 [+1.3, +10.1] | 0.05 / 0.05 (max 87.6) | 0.05 / 0.05 (max 83.2) |
| public_health | base+swap | 83 (57) | 70.3 [60.4, 79.6] | 62.3 [51.5, 73.0] | 66.5 [57.9, 74.9] | +8.0 [-0.7, +17.1] | +3.8 [-2.2, +10.4] | 81.4 [75.6, 87.1] | +2.0 [+0.5, +3.7] | 0.10 / 0.05 (max 72.7) | 0.10 / 0.05 (max 71.0) |
| public_health | twins | 12 (12) | 94.2 [82.3, 100.0] | 82.0 [64.7, 96.4] | 90.6 [78.7, 99.5] | +12.2 [+0.0, +27.2] | +3.6 [-1.6, +10.0] | 94.2 [88.1, 98.9] | +3.8 [+0.3, +8.7] | 0.05 / 0.05 (max 87.8) | 0.05 / 0.05 (max 83.8) |
