# Implied horizons: the horizon the model acts on, and whether a readout predicts it better than the text. Qwen3-8B (box imp, run 2026-12-01 UTC)

Spec: `SPEC.md` (pre-registered and committed before renting; amendments in its §8 change no criterion). Code: `bank.py` (prompts), `run.py` (box phases A/V/G/S), `analyze.py`; tests in `tests/` (13 pass). Results: `~/SPAR/results/imp/imp/` (`analysis.json` holds every number below; `A_rows.jsonl`, `A_states.npz`, `verbal.jsonl`, `G_traces.jsonl`, `S_rows.jsonl`, `log.txt`).

**Setup.** Qwen3-8B, fp32 scoring (TF32 matmuls), thinking off unless stated. Every prompt offers 10,000 dollars in 1 week against 500,000 (50×, primary) or 50,000 (5×) in d. d is swept over 11 far delays from 1 month to 100 years, in both option orders. y = logit(far) − logit(near) at `I choose:`, averaged over the two orders.

The **revealed horizon** of a cue is the far delay where P(far) = σ(y) crosses 0.5 (logistic fit on log10 d). It is *identifiable* if y changes sign from + to − inside the sweep, and *censored* if P(far) stays on one side.

There are 194 cue contexts in two frames: T (round 4's T0 template, cue in the CONSTRAINT line) and P (a user turn, or a system prompt). Readouts are ridge probes fit only on 140 explicit prompts whose horizons are not used in the sweep. They are applied at the cue's tokens (primary: L16, mean over the cue span) and at the prompt end. Text baselines: an interval per cue written before the run (E21's for the B3 personas), and the model's own answer to "What time horizon applies here, in years?" (thinking off, separate query). Label mass ≥ 0.98 in every class.

## Findings against the pre-registered criteria

| criterion | result | verdict |
|---|---|---|
| G, frame T (explicit numbers) | 9/9 identifiable; Spearman 1.00; slope 0.86; median +0.28 decades | **pass** |
| G, frame P (explicit numbers in prose) | 26/27 identifiable; Spearman 0.74 [0.38, 0.95]; slope 0.70 | **fail** (< 0.8) |
| K1, number-free identifiable | 75/110 = 68% | pass |
| K2, readout vs text (ΔS, primary L16 cue_mean) | −0.13 [−0.31, +0.02] | **kill** (point ≤ 0) |
| beyond the text (ΔR², pre-registered) | +0.067 [+0.038, +0.096] | positive, but see 3 |
| K3, numeral confound on age personas | not triggered (the revealed horizon does not fall with age) | not triggered |

1. **The revealed horizon works for explicit numbers in the T0 template; in prose it depends on the wording.**
   - Frame T, 50×: 2 months → 0.45 y, 9 months → 1.6 y, 3 years → 5.7 y, 11 years → 26 y, 80 years → 71 y. The switch sits about 0.28 decades (×1.9) past the stated horizon and is monotone in it.
   - At 5× the switch moves by only −0.16 decades, so it is a horizon, not a discount rate.
   - Frame P fails the gate because of one scaffold: "I need this money within {H}; anything that arrives later is no use to me". It switches at 0.14 → 9.7 y up to H = 20 y, then falls again: 45 years → 2.3 y, 80 years → 1.0 y (Spearman 0.55).
   - The other two scaffolds order perfectly (0.98, 1.00). By the rule in the spec, frame-P values below are *switch points*, not calibrated horizons.

2. **Thinking off, most implied horizons do not act as horizons at all.** Revealed horizons by class at 50×. The no-horizon reference is 71 y in frame T and 4.6 y in frame P (median of 4 lead-ins).

   | class (n) | identifiable / censored low / high / none | below no-horizon ref. by > 0.3 dec (exploratory) | median revealed |
   |---|---|---|---|
   | life events (9) | 9 / 0 / 0 / 0 | **0%** | 63 y |
   | newborn_age, same rungs as a number (9) | 9 / 0 / 0 / 0 | 44% | 40 y |
   | calendar (8) | 7 / 1 / 0 / 0 | 75% | 11 y |
   | vague (5) | 3 / 1 / 1 / 0 | 40% | 42 y |
   | persona_user, number-free (40) | 16 / 16 / 1 / 7 | 75% | 0.10 y |
   | persona_system (48) | 40 / 3 / 2 / 3 | 33% (35% above) | 4.2 y |
   | age_new (24) | 24 / 0 / 0 / 0 | 29% (54% above) | 10 y |
   | open: "open-ended" / "no time limit" | identifiable | 0% | 69 y / 91 y |

   - **Life events are ignored.** "Until your newborn child starts crawling" switches at 67 years, "learns to walk" at 42, "starts preschool" at 62: all at the no-horizon level.
   - The same rungs written as an age do act: "is 7 months old" switches at 0.15 y, "is 3 years old" at 9.7 y.
   - Thinking off, the life-event phrase is not converted to years. The verbal estimate agrees: "starts crawling" → 3, "learns to walk" → 18, "retires" → 180.
   - Phrases that name a unit do act: "until the end of this week / month / year / quarter" switch at ≤ 0.08, 0.25, 2.5 and 5.5 y. A unit-word lookup orders the 6 calendar cues that have one at Spearman 0.94 against the revealed horizon.
   - "The short term" acts (0.16 y); "the medium term" (42 y) and "the long term" (92 y) sit at the ceiling.
   - Urgent user personas act strongly: 16 of 40 pick the week-away 10,000 over 500,000 even at a 1-month delay.

3. **K2 kills: the cue readout predicts the revealed horizon worse than the text, and its gain on the choice is mostly cue-class information.** Pooled number-free identifiable contexts (n 75):

   | predictor | Spearman with revealed [95% CI] | median abs. error, decades |
   |---|---|---|
   | interval (pre-registered) | **0.76 [0.65, 0.83]** | 0.59 |
   | verbal estimate | 0.73 [0.59, 0.82] | **0.42** |
   | readout L16 cue_mean (primary) | 0.63 [0.44, 0.75] | 0.68 |
   | readout L8 cue_mean | 0.74 [0.60, 0.84] | 0.65 |
   | readout L16 cue_last | 0.66 [0.52, 0.77] | 0.82 |
   | readout L16 prompt end | 0.47 [0.26, 0.64] | 0.85 |

   - ΔS (primary) is −0.13 [−0.31, +0.02]. No readout beats the better text baseline. The best, L8 cue_mean (not the pre-registered primary), ties it (ΔS −0.02 [−0.16, +0.10]). The prompt-end readout is clearly worse (−0.29 [−0.51, −0.10]).
   - By class (identifiable + censored), readout vs verbal and interval:
     - persona_user: 0.20 [−0.19, 0.54] vs 0.54 [0.24, 0.78] and 0.44.
     - persona_system: 0.52 [0.25, 0.72] vs 0.74 and 0.78.
     - calendar: 0.91 vs 0.89 and 0.93.
     - life: 0.70 vs 0.59 and 0.68. All life values sit at the ceiling, so this is ordering noise.
   - The probes themselves are fine on numbers: held-out explicit R² 0.95–0.99 at every site (the L16 cue_mean alpha is at the grid's lower edge, flagged). On personas they compress to a narrow band: age_new reads 1.8–2.3 y at every age.
   - **Beyond the text.** Adding the readout to the text baselines raises the held-out R² of y from 0.50 to 0.57 (ΔR² +0.067 [+0.038, +0.096]; AUC 0.86 → 0.88; GroupKFold by cue, 1661 cells, 135 cues).
   - *Exploratory:* the text also gives away the cue class. With the class (one-hot and × t_far) in the base, base R² is 0.63 and the readout adds only +0.012 [−0.004, +0.029]. Most of the readout's increment was which kind of cue it was.

4. **K3: not triggered, because thinking off the behaviour does not follow the age's meaning.**
   - Revealed horizon vs age (age_b3 + age_new, n 32): Spearman +0.07 [−0.33, +0.46]. The pre-registered intervals fall with age (−0.88).
   - age_new is an inverted U: 22 → 1.0 y, 35 → 7.6, 45–55 → 9, 75 → 5.7, 85 → 4.3, 95 → 2.1 y.
   - The primary readout vs age: +0.23 [−0.15, +0.54]. At L8 the cue mean tracks the age numeral (+0.68 [0.44, 0.83]) while behaviour does not.
   - Within age_new the primary readout runs *against* the revealed horizon (−0.48 [−0.79, −0.09]).
   - Thinking on (exploratory, one scaffold, 8 ages): the revealed horizon follows the meaning (Spearman with the interval 0.67) and the readout runs against it (−0.86). That is the confound the spec feared, but on 8 points and outside the pre-registered test.

5. **Thinking on (760 traces, 76 contexts, 5 delays, 50×): life events become horizons, and the switch moves toward near.**
   - Force-closed 2.9%. Paired with thinking off on natural traces, y moves −2.67 logits [−3.48, −1.91].
   - The thinking-on revealed horizon correlates with thinking off at 0.78 [0.61, 0.88] and is 0.26 decades shorter (median). The no-horizon prompt switches at 8.4 y thinking on, against 71 y off.
   - **Life events:** crawling 0.56 y, walk 2.1, preschool 7.6, high school 16, kindergarten 24, college 25, own children 28 (retires and grandchildren not identifiable). Spearman with the interval is 0.96 on (n 7) against 0.26 off.
   - 94% of life traces state a duration; their medians (0.8, 1.5, 5, 5, 13, 18, 30, 65 y) follow the events, as in round 4.
   - Against the thinking-on revealed horizon (n ≈ 70):
     - interval 0.86 [0.77, 0.91]
     - verbal estimate (thinking off) 0.80 [0.69, 0.87]
     - durations stated in the reasoning 0.60 [0.33, 0.78] (median error 0.30 decades, n 55)
     - readout 0.55 [0.35, 0.72]
   - Persona traces rarely state a duration (user 15%, system 3%); explicit and life traces almost always do.

## What this says

- **The revealed horizon is a usable behavioural measure.** Sweep the far delay and find the switch: it recovers explicit horizons in the T0 template and barely moves with a 10× change of the reward ratio. In free prose it depends on wording; one plausible-sounding phrasing ("I need this money within 80 years") reads as urgent.
- **Thinking off, the model acts only on what it can read off the words.** It follows numbers, "end of the month" and urgency. It does not act on events that need a conversion: life events sit at the no-horizon level.
- **Thinking on, the reasoning does the conversion and the choice follows** (life rungs in order, 0.96).
- **For monitoring, this run is negative.**
  - Where the text doesn't give the number away, a horizon probe fit on explicit prompts predicts what the model acts on worse than a hand-written interval or the model's own answer.
  - The extra choice information the probe carries is mostly the cue's class.
  - On age personas it can run against behaviour.
  - The readout is a duration code, as `curve_outside_toy` found, not a read of the horizon the model acts on.

## Predictions (SPEC §4) against results

- G passes in frame T and is weaker in frame P: right, and frame P fails.
- Life and calendar mostly identifiable: right, but life is identifiable only at the ceiling.
- "Many personas censored high": wrong. persona_user is censored *low* (16/40).
- Verbal beats the readout on personas: right (0.54 vs 0.20, 0.74 vs 0.52), and K2 kills, as predicted.
- Readout competitive on life and calendar: right on calendar; on life nothing is informative thinking off.
- K3 triggers for age_new: wrong as pre-registered, since behaviour doesn't follow age thinking off. The readout does run against the revealed horizon within age_new.

## Caveats

- One T-frame template with one scenario, and the life-event ladder all under one "newborn child" frame. Persona intervals are E21's (and mine for the age scaffolds), written before the run but rough.
- Revealed horizons in frame P are switch points (gate failed). Its no-horizon reference varies 1.4–7.1 y across four lead-ins.
- The verbal estimate is a whole number of years, so short horizons tie at "0" (16 contexts, set to 0.1 y; amendment 1).
- The primary probe's alpha sits at the grid's lower edge (0.1). Ridge at L8 (alpha 100) did slightly better, but it wasn't the pre-registered primary.
- The trace duration coder catches the age itself ("I'm 85 years old") in age-persona traces, so "stated duration" means nothing there. It is reported only pooled.
- Thinking on uses 5 delays (3 months–60 years), so its switches are coarser and censor at 0.25 and 60 y.
- Exploratory analyses (class-controlled ΔR², the "below the no-horizon reference" share, per-scaffold gate, per-class thinking-on comparison) were added after seeing results (SPEC §8, amendment 3).
- Greedy decoding, one trace per item; Qwen3-8B only.

## Spend

- Box imp: A100 SXM4 80 GB (France, instance 63579685, $1.002/hr), rented about 21:55 UTC.
- Timing: phase A (8,676 scored rows with states) 2.7 min, V 4 s, G (760 traces) 54 min, S 3 min. The job finished at 23:03 and the job wrapper stopped the box at 23:28.
- Cost: 1.55 h ≈ **$1.55 compute**, plus disk while stopped until it was destroyed at about 01:12 UTC (cents). About **$1.6, or about $1.7 with vast's ~4%, of the $6 cap.**
- Teardown: the session was away while the box stopped itself. Results were copied off the stopped box (`just vastai copy`) and it was destroyed with `just box=imp down --force`. `just status` afterwards lists only other sessions' boxes.
- At the start of G the phase-A fp32 model was still in GPU memory, which caused a burst of out-of-memory retry warnings. Every batch completed.

## Files

- `jared/autoresearch/implied_revealed/`:
  - `SPEC.md`, `REPORT.md`
  - `bank.py`, with its data files `bank.jsonl`, `verbal.jsonl`, `think.jsonl`, `b3_personas.jsonl`
  - `run.py`, `analyze.py`
  - `box_imp.sh`, `box_job.sh` (copy of `box_genpatch_job.sh`)
  - `tests/`: `test_bank.py`, `test_analyze.py`, `test_run_smoke.py`
- Results: `~/SPAR/results/imp/imp/`.
