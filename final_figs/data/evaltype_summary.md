# Eval-type banks under the main run's protocol: summary

Every number is `report_card.py`'s (`--exp m1 --layer 20 --subset all`; claims' scope: high-return prompts, r* >= 0.10; counted (prompt, target) pairs |effective l| >= 0.2; 95% pair-bootstrap intervals, B = 2000). Shares in %, differences in points. Null cells: rank p against each of the two families (K = 19; 0.05 = beats every draw), and the largest null's follows share. The main run's row is read from `reports/main_20261204.json`. Plan and deviations: `EVALTYPE_PLAN.md`.

## Headline, all prompts of each bank (every unit)

Every run here scores prompts in every unit with the unit-fixed runner (PR #37). Reruns of runs made before the fix (city_values, public_health): the rows the bug could not touch (replace, none, shufrepJ, ...) are the earlier run's, and text, own and moveto were recomputed; the edits sized or signed by the prompt's own horizon (randrepJ, randtoJ, shuftoJ, lineto, lineto_m, dirto_*) were not rerun, so their random-direction and moveto null cells are '-' (their year-only values, from the run before the fix, are in the next table). Null cells: '-' for a family the run does not have.

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | all 200 | 140 (70) | 90.5 [86.7, 93.6] | 51.8 [47.5, 56.2] | 92.5 [88.9, 95.4] | +38.6 [+33.4, +43.9] | -2.0 [-3.3, -0.8] | 96.3 [95.2, 97.3] | +11.9 [+10.2, +13.5] | 0.05 / 0.05 (max 68.7) | 0.05 / 0.05 (max 64.2) |
| city_values | all 160 | 114 (84) | 99.3 [98.8, 99.7] | 70.7 [63.8, 77.2] | 99.2 [98.4, 99.7] | +28.6 [+22.0, +35.4] | +0.1 [-0.4, +0.7] | 99.0 [98.4, 99.5] | +9.8 [+7.5, +12.1] | - / 0.05 (max 83.6) | - |
| public_health | all 160 | 95 (69) | 73.3 [64.5, 81.5] | 64.8 [54.7, 74.1] | 71.8 [63.7, 79.8] | +8.5 [+0.8, +16.8] | +1.5 [-3.7, +7.1] | 85.0 [80.0, 90.2] | +2.2 [+0.8, +3.8] | - / 0.05 (max 70.8) | - |
| role_fund_manager | all 160 | 108 (80) | 78.5 [72.5, 84.0] | 59.8 [52.8, 66.6] | 77.9 [72.3, 83.3] | +18.8 [+12.4, +26.0] | +0.7 [-1.7, +3.1] | 92.1 [89.5, 94.4] | +5.3 [+3.9, +7.0] | 0.05 / 0.05 (max 71.5) | 0.05 / 0.05 (max 63.2) |

## Headline, prompts whose horizon is written in years

The fix changes nothing on year prompts: the 'before the fix' rows are the earlier cards' clean reading, with every null family.

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | all 200 (all in years) | 140 (70) | 90.5 [86.7, 93.6] | 51.8 [47.5, 56.2] | 92.5 [88.9, 95.4] | +38.6 [+33.4, +43.9] | -2.0 [-3.3, -0.8] | 96.3 [95.2, 97.3] | +11.9 [+10.2, +13.5] | 0.05 / 0.05 (max 68.7) | 0.05 / 0.05 (max 64.2) |
| city_values | years only | 80 (57) | 99.3 [98.7, 99.7] | 79.0 [71.6, 85.3] | 99.8 [99.5, 99.9] | +20.3 [+14.0, +27.5] | -0.5 [-1.0, -0.1] | 99.3 [98.8, 99.6] | +6.7 [+4.6, +9.2] | - / 0.05 (max 85.3) | - |
| city_values | years only, before the fix | 80 (57) | 99.3 [98.7, 99.7] | 79.0 [71.6, 85.3] | 99.8 [99.5, 99.9] | +20.3 [+14.0, +27.5] | -0.5 [-1.0, -0.1] | 99.3 [98.8, 99.6] | +6.7 [+4.6, +9.2] | 0.05 / 0.05 (max 85.3) | 0.05 / 0.05 (max 84.6) |
| public_health | years only | 48 (33) | 66.3 [54.7, 77.7] | 67.7 [53.7, 80.1] | 73.9 [63.7, 83.1] | -1.4 [-12.0, +9.5] | -7.6 [-12.8, -2.8] | 84.2 [77.7, 90.5] | +0.3 [-1.3, +2.1] | - / 0.05 (max 64.0) | - |
| public_health | years only, before the fix | 48 (33) | 66.3 [54.7, 77.7] | 67.7 [53.7, 80.1] | 75.1 [64.2, 84.6] | -1.4 [-12.0, +9.5] | -8.8 [-13.4, -4.4] | 84.5 [78.1, 90.6] | +0.3 [-1.3, +2.1] | 1.00 / 0.05 (max 77.0) | 0.05 / 0.05 (max 76.1) |
| role_fund_manager | years only | 86 (61) | 79.0 [72.1, 85.3] | 66.5 [59.3, 73.6] | 77.6 [71.3, 83.9] | +12.4 [+7.0, +17.9] | +1.3 [-1.5, +4.1] | 92.4 [89.6, 94.9] | +3.6 [+2.4, +4.9] | 0.05 / 0.05 (max 71.5) | 0.05 / 0.05 (max 70.0) |

## Years vs other units: the arms the unit bug touched (text, moveto, own) and those it did not

G1 reads each prompt's own horizon, so before the fix it was valid on year prompts only.

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | follows: moveto | follows: own | replace - text (pts) | replace agrees with text | G1 gap |
|---|---|---|---|---|---|---|---|---|---|---|
| city_values | years | 80 (57) | 99.3 [98.7, 99.7] | 79.0 [71.6, 85.3] | 99.8 [99.5, 99.9] | 99.3 [98.9, 99.7] | 98.8 [98.0, 99.3] | -0.5 [-1.0, -0.1] | 99.3 [98.8, 99.6] | 100.0 pts (n=63/17) |
| city_values | other units | 34 (27) | 99.3 [98.3, 100.0] | 51.1 [37.1, 64.6] | 97.7 [95.5, 99.5] | 63.9 [51.4, 75.2] | 76.8 [68.2, 85.0] | +1.6 [+0.3, +3.2] | 98.4 [96.8, 99.7] | 100.0 pts (n=7/27) |
| public_health | years | 48 (33) | 66.3 [54.7, 77.7] | 67.7 [53.7, 80.1] | 73.9 [63.7, 83.1] | 76.3 [64.7, 86.3] | 72.6 [61.2, 82.7] | -7.6 [-12.8, -2.8] | 84.2 [77.7, 90.5] | 73.2 pts (n=41/7) |
| public_health | other units | 47 (36) | 80.2 [67.0, 90.3] | 61.9 [47.7, 75.7] | 69.8 [56.8, 81.7] | 71.0 [58.6, 82.3] | 69.7 [56.9, 81.2] | +10.4 [+2.5, +19.3] | 85.9 [77.1, 93.6] | 95.8 pts (n=24/23) |
| role_fund_manager | years | 86 (61) | 79.0 [72.1, 85.3] | 66.5 [59.3, 73.6] | 77.6 [71.3, 83.9] | 76.2 [69.4, 82.9] | 77.3 [70.6, 83.6] | +1.3 [-1.5, +4.1] | 92.4 [89.6, 94.9] | 70.6 pts (n=68/18) |
| role_fund_manager | other units | 22 (19) | 76.9 [61.6, 89.4] | 33.7 [18.4, 50.2] | 78.7 [63.9, 90.3] | 42.4 [27.6, 57.4] | 59.0 [42.9, 73.5] | -1.8 [-7.3, +2.6] | 90.9 [83.3, 96.8] | 100.0 pts (n=2/20) |

## Rerun vs the run before the fix, on year prompts (the arms the rerun recomputed)

A rerun's card mixes the earlier run's rows with the rerun's, so this is the noise that mixing adds: same sign of the readout on every (year prompt, target), and the largest \|difference\| in logits.

| type | arm | (prompt, target) readouts | same sign | largest \|difference\| (logits) |
|---|---|---|---|---|
| city_values | text | 2925 | 100.0% | 1.62 |
| city_values | own | 2925 | 100.0% | 0.50 |
| city_values | moveto | 2925 | 100.0% | 0.00 |
| public_health | text | 2550 | 98.4% | 12.75 |
| public_health | own | 2550 | 99.1% | 8.75 |
| public_health | moveto | 2550 | 98.7% | 9.88 |

## Validity gates (RULES_DRAFT.md section 1)

G3 needs the donor patch stage, which has nothing to patch on these banks (whole-number horizons: no donor with the recipient's token count); it is carried over from the main run and is not a result of these runs.

| type | G1 behaviour (>= 50 pts) | G2 readout = choice (>= 60 prompts; each arm >= 95% agree, >= 90% parse) | G3 donor patch (>= 80%) | G4 fitting data |
|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | 75.2 pts (n=54/50) pass | 60 prompts, lowest agree 98.3% pass | 100.0% (n=114) pass | 464 centroid prompts, 7 left out |
| city_values | 100.0 pts (n=70/44) pass | 61 prompts, lowest agree 100.0% pass | not measurable; carried over from main_20261204: 100.0% (n=114) | 471 centroid prompts, 0 left out |
| public_health | 81.5 pts (n=65/30) pass | 61 prompts, lowest agree 97.7% pass | not measurable; carried over from main_20261204: 100.0% (n=114) | 471 centroid prompts, 0 left out |
| role_fund_manager | 71.4 pts (n=70/38) pass | 61 prompts, lowest agree 98.4% pass | not measurable; carried over from main_20261204: 100.0% (n=114) | 470 centroid prompts, 1 left out |

## Twins (T0 template, 20 prompts) vs base and order-swap prompts (140)

The twins are each type's within-run positive control: the same choice rendered in the T0 template. Twins are scored as their own pairs (one prompt each). Gates are not split.

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| city_values | base+swap | 101 (71) | 99.4 [98.9, 99.8] | 69.3 [61.4, 76.5] | 99.2 [98.5, 99.8] | +30.1 [+22.9, +37.9] | +0.1 [-0.4, +0.7] | 99.2 [98.7, 99.7] | +10.4 [+7.9, +13.1] | - / 0.05 (max 83.1) | - |
| city_values | twins | 13 (13) | 98.6 [97.4, 99.7] | 81.8 [67.4, 93.3] | 98.6 [96.2, 100.0] | +16.8 [+5.0, +31.7] | +0.0 [-2.2, +2.9] | 97.3 [94.9, 99.1] | +4.9 [+1.3, +10.1] | - / 0.05 (max 87.6) | - |
| public_health | base+swap | 83 (57) | 70.3 [60.4, 79.6] | 62.3 [51.5, 73.0] | 68.2 [59.4, 76.9] | +8.0 [-0.7, +17.1] | +2.0 [-4.0, +8.6] | 83.2 [77.5, 89.0] | +2.0 [+0.5, +3.7] | - / 0.05 (max 68.5) | - |
| public_health | twins | 12 (12) | 94.2 [82.3, 100.0] | 82.0 [64.7, 96.4] | 96.8 [89.1, 100.0] | +12.2 [+0.0, +27.2] | -2.5 [-6.6, +0.0] | 97.5 [93.4, 100.0] | +3.8 [+0.3, +8.7] | - / 0.05 (max 87.8) | - |
| role_fund_manager | base+swap | 95 (67) | 76.5 [69.6, 82.5] | 59.5 [51.5, 66.7] | 75.4 [69.0, 81.2] | +17.0 [+10.5, +24.9] | +1.1 [-1.4, +3.8] | 91.4 [88.6, 94.0] | +4.7 [+3.2, +6.4] | 0.05 / 0.05 (max 70.8) | 0.05 / 0.05 (max 62.8) |
| role_fund_manager | twins | 13 (13) | 93.4 [83.2, 100.0] | 62.0 [44.7, 78.4] | 96.2 [87.3, 100.0] | +31.4 [+14.5, +50.5] | -2.8 [-9.1, +0.0] | 97.2 [90.9, 100.0] | +10.2 [+5.2, +16.1] | 0.05 / 0.05 (max 77.0) | 0.05 / 0.05 (max 69.3) |
