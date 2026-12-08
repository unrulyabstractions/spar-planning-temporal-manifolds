# Eval-type banks under the main run's protocol: summary

Every number is `report_card.py`'s (`--exp m1 --layer 20 --subset all`; claims' scope: high-return prompts, r* >= 0.10; counted (prompt, target) pairs |effective l| >= 0.2; 95% pair-bootstrap intervals, B = 2000). Shares in %, differences in points. Null cells: rank p against each of the two families (K = 19; 0.05 = beats every draw), and the largest null's follows share. The main run's row is read from `reports/main_20261204.json`. Plan and deviations: `EVALTYPE_PLAN.md`.

## Headline, all prompts of each bank

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | all 200 | 140 (70) | 90.5 [86.7, 93.6] | 51.8 [47.5, 56.2] | 92.5 [88.9, 95.4] | +38.6 [+33.4, +43.9] | -2.0 [-3.3, -0.8] | 96.3 [95.2, 97.3] | +11.9 [+10.2, +13.5] | 0.05 / 0.05 (max 68.7) | 0.05 / 0.05 (max 64.2) |
| city_values | all 160 | 114 (84) | 99.3 [98.8, 99.7] | 70.7 [63.8, 77.2] | 88.6 [84.4, 92.4] | +28.6 [+22.0, +35.4] | +10.7 [+6.9, +14.9] | 88.4 [84.4, 92.1] | +9.8 [+7.5, +12.1] | 0.05 / 0.05 (max 83.6) | 0.05 / 0.05 (max 74.9) |

## Validity gates (RULES_DRAFT.md section 1)

G3 needs the donor patch stage, which has nothing to patch on these banks (whole-number horizons: no donor with the recipient's token count); it is carried over from the main run and is not a result of these runs.

| type | G1 behaviour (>= 50 pts) | G2 readout = choice (>= 60 prompts; each arm >= 95% agree, >= 90% parse) | G3 donor patch (>= 80%) | G4 fitting data |
|---|---|---|---|---|
| main_20261204 (t0_eval_s1) | 75.2 pts (n=54/50) pass | 60 prompts, lowest agree 98.3% pass | 100.0% (n=114) pass | 464 centroid prompts, 7 left out |
| city_values | 89.7 pts (n=78/34) pass | 61 prompts, lowest agree 99.7% pass | not measurable; carried over from main_20261204: 100.0% (n=114) | 471 centroid prompts, 0 left out |

## Twins (T0 template, 20 prompts) vs base and order-swap prompts (140)

The twins are each type's within-run positive control: the same choice rendered in the T0 template. Twins are scored as their own pairs (one prompt each). Gates are not split.

| type | prompts | high-return prompts (pairs) | follows: replace | follows: none | follows: text | replace - none (pts) | replace - text (pts) | replace agrees with text | replace: logit toward target | replace vs replace-sized nulls: p (rand / shuf) | moveto vs moveto-sized nulls: p (rand / shuf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| city_values | base+swap | 101 (71) | 99.4 [98.9, 99.8] | 69.3 [61.4, 76.5] | 87.8 [83.1, 92.0] | +30.1 [+22.9, +37.9] | +11.5 [+7.3, +16.3] | 87.8 [83.2, 92.0] | +10.4 [+7.9, +13.1] | 0.05 / 0.05 (max 83.1) | 0.05 / 0.05 (max 73.8) |
| city_values | twins | 13 (13) | 98.6 [97.4, 99.7] | 81.8 [67.4, 93.3] | 94.5 [87.8, 99.6] | +16.8 [+5.0, +31.7] | +4.1 [-1.4, +11.4] | 93.1 [86.5, 97.9] | +4.9 [+1.3, +10.1] | 0.05 / 0.05 (max 87.6) | 0.05 / 0.05 (max 83.2) |
