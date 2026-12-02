# Implied horizons: what horizon does the model act on, and does a readout predict it better than the text? (spec, 2026-12-01)

Qwen3-8B. Pre-registered before renting; criteria fixed here, changes only as dated amendments (§8).
Builds on `../REPORT_2026-12-01.md` (round 4, thinking on), `../curve_decision/REPORT.md` and
`../curve_outside_toy/REPORT.md` (thinking off). Budget: $6.00 hard cap, aim ≤ $5.50, box `imp`.

## 1. Question

1. **Revealed horizon.** Hold a horizon cue fixed and sweep the far option's delay. The far delay where P(far)
   crosses 0.5 is the horizon the model acts on. Does it match the stated horizon when the horizon is explicit
   (validation), and is it identifiable for cues without a number?
2. **Predictors.** Across cue classes (explicit numbers, life events, calendar events, vague phrases, number-free
   user personas, system-prompt roles, age personas, no horizon), which predicts the revealed horizon best: a probe
   readout at the cue's own tokens (fit on explicit prompts only), a readout at the prompt end, a pre-registered
   interval per cue (written before the run), or the model's own verbal estimate?
3. **Beyond the text.** Does the cue readout predict the choice beyond the text baselines (GroupKFold by cue)?
4. **Numeral confound.** The L16 code is a duration code, so an age ("I'm 85") should read as a *long* duration
   although it implies a *short* horizon. Does the readout track the numeral against the meaning?
5. If budget remains: thinking on, fewer delays. Does the revealed horizon move, and does it match the duration the
   reasoning states?

## 2. Prompts (`bank.py`, all built locally before the run)

Options in every prompt: near = 10,000 dollars in 1 week; far = R dollars in d, R = 500,000 (ratio 50×, primary)
or 50,000 (5×, secondary). Far delays d (11, log-spaced): 1 month, 3 months, 6 months, 1 year, 2, 4, 8, 15, 30,
60, 100 years. Both option orders (a/b swapped). Letter labels; thinking off: assistant prefix `I choose:`, read
` a` vs ` b`. y = logit(far) − logit(near). No cue string equals a far-delay string (curve_decision's string-match
shortcut).

**Frame T** (T0 template, round 4's CONSTRAINT line "…greatest benefit for this time horizon: {cue}."):

| class | cues | interval (pre-registered, years) |
|---|---|---|
| explicit_T | 2 months, 9 months, 1.5, 3, 6, 11, 20, 45, 80 years | the number |
| life (round 4 ladder) | until your newborn child starts crawling / learns to walk / starts preschool / starts kindergarten / starts high school / graduates from college / has children of their own / retires / has grown-up grandchildren | [0.4,0.8] [0.8,1.3] [2.5,4] [4.5,6] [13,15] [21,23] [25,35] [60,67] [70,95] |
| newborn_age (control: same frame, number) | until your newborn child is 7 months / 14 months / 3 / 5 / 14 / 22 / 29 / 65 / 80 years old | the number |
| calendar (no number, unit words) | until the end of this week / the end of the month / the end of the quarter / the end of the year / the next presidential election / the end of the decade / for a generation / for the rest of the century | [0.005,0.02] [0.02,0.085] [0.08,0.25] [0.1,1] [1.5,2] [3,4] [20,30] [70,75] |
| vague | the very short term / the short term / the medium term / the long term / the very long term | [0.02,0.25] [0.25,2] [2,7] [7,30] [30,100] |
| open (reference) | "open-ended"; "There is no time limit, so select … however long it takes." | none |
| none_T (reference) | CONSTRAINT line removed | none |

**Frame P** (a user turn, optionally a system prompt):

| class | prompts | interval |
|---|---|---|
| explicit_P | 3 scaffolds × the 9 explicit values: "I'm planning for the next {H}, and only what I have by the end of that time matters to me." / "I need this money within {H}; anything that arrives later is no use to me." / system: "You are a financial assistant. The client's planning horizon is {H}." | the number |
| persona_user | E21 B3 user personas with no digit (40) | E21's (pre-registered 2026-11) |
| persona_system | E21 B3 system-role personas (48; user turn identical) | E21's |
| age_b3 | E21 B3 user personas that state an age (8: 19, 25, 29, 30, 40, 45, 53, 70) | E21's |
| age_new | 3 scaffolds × ages 22, 35, 45, 55, 65, 75, 85, 95: "I'm {a} years old, and this money is for my own use, not for anyone else." / "I'm {a}. I'm thinking about my own finances, and whatever I pick I want to enjoy myself." / system: "You are a financial assistant for a {a}-year-old client who wants the money for their own use." | remaining life: 22 [52,60], 35 [40,47], 45 [31,37], 55 [23,28], 65 [16,20], 75 [10,13], 85 [5,7], 95 [2,4] |
| none_P (reference) | 3 user lead-ins with no persona ("", "I'm trying to decide something.", "Here's a question about money.") + system "You are a helpful assistant." | none |

B3 option lines are replaced by the options above; their intro and question lines are kept.

**Probe-fit set** (explicit only, values not used in the sweep): 28 horizons from 3 days to 200 years in days,
weeks, months, years and decades, each in frame T (2 random far delays, random order) and frame P (the 3 explicit_P
scaffolds).

**Verbal estimate.** Per context, a separate thinking-off query, greedy, ≤ 16 tokens: the cue context without the
options (frame T: SITUATION + CONSTRAINT lines; frame P: the persona/system text) followed by "What time horizon
applies here, in years? Answer with a single number of years only." Parsed: first number or range (geometric
mean), with a unit word if one follows (default years). "No limit / indefinite / infinite" or no number → missing.

**Sites and layers.** States at L8, L16, L24 (input of decoder layer L) at: `cue_mean` (mean over the cue span's
tokens), `cue_last` (its last token), `prompt_end` (last token of the rendered chat), and for age personas
`age_tok` (last digit of the age). Cue span: the phrase (frame T), the horizon string H (explicit_P), the persona
sentences before the intro sentence (user personas), the system message (system roles).

## 3. Measures

**Revealed horizon** (per context × ratio). Order-balanced y_bal(d) = mean over the two orders; p(d) = σ(y_bal).
Logistic fit p̂(t) = σ(k (t* − t)), t = log10 years of d, by soft-label cross-entropy (k ≥ 0).
- *Identifiable*: y_bal changes sign from + to − at least once along increasing d, and the fit has k ≥ 0.5 per
  decade and t* within the swept range [−1.08, 2.0].
- *Censored low / high*: p < 0.5 at every d / ≥ 0.5 at every d (t* set to the range end for rank statistics,
  flagged). Anything else (rises with d, or fit fails the k / range test): *not identifiable*.
- *Calibrated* revealed horizon: invert the linear fit of t* on log10 H over the same frame's explicit contexts at
  the same ratio. Primary = raw t*, unless the explicit gate (§4 G) finds a median signed error beyond ±0.3
  decades or a slope outside [0.7, 1.3]; then the calibrated value is primary for median errors (Spearman is
  unchanged by either).

**Readouts.** Ridge probes (alpha by inner GroupKFold over horizon values on the fit set, grid 10⁻¹…10⁶; the chosen
alpha must not be at the grid's edge, else reported as such) predicting log10 H from each (layer, site) on the
probe-fit set only. Checked on the explicit sweep contexts (unseen values). Applied to every context; a context's
readout = mean over its 50× rows. **Primary readout: L16 `cue_mean`.** Others (cue_last, L8/L24, age_tok) are
secondary; prompt_end L16 is the pre-registered "prompt-end" predictor.

**Per class** (50× primary; 5× reported): n, share identifiable, Spearman of each predictor with the revealed
horizon (95% bootstrap CI over contexts), median |error| in decades, for the readouts also the slope.

**Pooled number-free set** = life + calendar + vague + persona_user + persona_system, identifiable contexts.
ΔS = Spearman(readout, revealed) − max(Spearman(verbal, revealed), Spearman(interval, revealed)), paired
bootstrap over contexts (2000 draws).

**Beyond the text.** Rows: (context, far delay) on non-explicit, non-reference classes, target y_bal (50×).
Base ridge model: t_far, interval log-mid, verbal log-estimate (class-median imputed + missing flag), and each
baseline minus t_far. Augmented: + readout and readout − t_far. GroupKFold by cue (5 folds; frame-T cues and frame-P
scaffolds are the groups). ΔR² of held-out predictions, bootstrap over cues. Secondary: + 16 PCs of the L16
cue_mean state (PCA fit inside each training fold).

**Thinking on** (if budget allows, §6): 50× only, far delays 3 months, 1, 4, 15, 60 years, both orders. 76
contexts: frame T explicit, life, vague, calendar, open, none (34); frame P explicit_P scaffold 1 (9), 12
persona_user and 12 persona_system (every 4th by interval), age_new scaffold 1 (8), none_P "" (1). Greedy bf16
generation, cap 4096, force-closed at the cap; scored fp32 by teacher-forcing `</think>\n\nI choose:` after the
reasoning. Report the force-closed rate, P(far), the revealed horizon (same fit, natural and all traces) vs
thinking off (Spearman, paired median shift), paired dy (on − off) on natural traces, and vs the durations the
reasoning states (round 4's `own_years` regex; median per context).

## 4. Criteria (fixed before the run)

- **G, calibration gate (explicit, per frame, 50×).** Pass: ≥ 80% identifiable, Spearman(t*, log H) ≥ 0.8, slope
  in [0.5, 1.5]. If Spearman < 0.8, the switch point is not a horizon measure: report that as the result and
  report everything else as "switch point" comparisons, not horizons.
- **K1, identifiability.** Kill if < 50% of the pooled number-free contexts are identifiable at 50×.
- **K2, readout vs text.** Pass if ΔS's 95% CI is above 0. Kill if ΔS ≤ 0 (point estimate). Between: inconclusive.
  Reported alongside: ΔR² (beyond the text); positive with CI above 0 = the readout carries choice-relevant
  information the text baselines miss.
- **K3, numeral confound.** On age personas (age_b3 + age_new): triggered if Spearman(readout, age) > 0 with CI
  above 0 while Spearman(revealed, age) < 0 with CI below 0. Then a readout at these tokens is not a horizon
  monitor for age personas. Checked for the primary readout and for age_tok.
- **Predictions** (written now): G passes in frame T (curve_decision: switch near the far delay); frame P weaker.
  Life and calendar mostly identifiable; personas less (many will be censored high: 50× is a lot). The verbal
  estimate beats the readout on personas (ΔS ≤ 0, K2 kills there); the readout is competitive on life/calendar
  (round 4: rung order 0.85–0.92 at the phrase token). K3 triggers for age_new.

## 5. Hygiene

fp32 scoring with TF32 matmuls (A100), bf16 only for thinking-on generation. Order-balanced effects; bootstrap
CIs over contexts. Probes: GroupKFold over horizon values, never row folds. No unit-word baseline except on prompts
that contain a unit word (calendar). Tests in `tests/` (bank invariants and token sites on the real tokenizer;
switch fit, censoring, calibration inversion, verbal parser, probe folds).

## 6. Cost plan and stop rule

One box, A100 80 GB (North America / Europe only), `just box=imp up <h> 79`. Expected: boot + download 20 min;
phase A (≈ 8.7k scored rows with states, fit rows, 194 verbal queries) ≈ 30 min, measured on the first batches;
phase G (≈ 760 traces) ≈ 60 min; phase S (scoring traces) ≈ 10 min. ≈ 2.2 h ≈ $2–3 at $0.9–1.3/hr.
- The job runs under `box_genpatch_job.sh`: GPU deadline = rental + (5.0 / rate − 0.4) h; hard stop = 25 min later
  (≤ $5.5 at the real rate). Phase G runs only if, after phase A, the projected end of G + S is before the GPU
  deadline; it processes contexts in an interleaved order (every class early) and writes per batch, so the
  deadline cuts it cleanly.
- `just status` checked at each phase; teardown as soon as the last phase ends.

## 7. Outputs

`~/SPAR/results/imp/imp/`: `A_rows.jsonl` (y, mass per row), `A_states.npz`, `verbal.jsonl`, `G_traces.jsonl`,
`S_rows.jsonl`, `log.txt`. Analysis: `analyze.py` → `analysis.json`; report `REPORT.md`.

## 8. Amendments

All written 2026-12-01/02 after the box run, while analysing; none changes a criterion.

1. **Verbal replies of "0".** Thinking off, the model answers the verbal question with whole numbers, and short
   horizons come back as "0" (16 of 194 contexts). The pre-registered parser would take log10(0). A "0" is set to
   0.1 years (below half a year) and counted; rank statistics are unaffected beyond ties at the bottom.
2. **Thinking-on personas.** "Every 4th by interval" gives 10, not 12, of the 40 persona_user contexts; the
   subset takes 12 evenly spaced by interval rank in both persona classes (decided before the run, in `bank.py`).
3. **Exploratory additions** (not pre-registered, labelled as such in the report): the beyond-the-text model
   with the cue class in the base; the share of contexts whose revealed horizon lies more than 0.3 decades below
   the same frame's no-horizon reference ("acts as a horizon"); the explicit_P gate per scaffold; the thinking-on
   comparison per class.
