# Does the steering curve exist outside the toy prompt? Qwen3-8B, thinking off (spec, 2026-11-30, not approved)

Budget $2 hard cap (Jared, 2026-11-30). Forward passes only, no generation.

## 1. Question

The curve we steer along (`curve-displace`, k = 4, L16, site `horizon_last`; bundles for L8/L16/L24/L32 in
`results/th/methods/Qwen3-8B/`) was fitted on T0 prompts at the unit token of "for this time horizon: 7 years",
over 10 days to 500 years. Does the same curve organise Qwen3-8B's states (thinking off) when the text is ordinary
decision making that mentions durations and dates but states no horizon?

Two separate claims, read at two positions:

- **(a) Time-expression tokens.** Does the last token of every time expression ("a 7-year loan", "lasts 18 months",
  "in two decades", "by 2045") land on the toy curve at its own duration? This is a general duration code.
- **(b) Prompt end.** In a prompt with one time expression, does the last input token sit on a prompt-end curve at
  that duration? This asks whether the decision as a whole carries an implicit time scale.

## 2. Banks (written locally, saved as jsonl with the character span of each time expression and its log10 days)

| bank | n | what | role |
|---|---|---|---|
| B0 toy | 200 | T0 extraction prompts, regimes near_only/both (horizon >= 10 days) | positive control (reproduces the fit); near/far delay tokens = same unit word, different role |
| B1 templated | ~200 | ~10 decision scenarios × a duration grid of 1 day–500 years, one time expression in a fixed slot | clean contrasts, below |
| B2 prose | 96 | E21's 24 LLM-written scaffolds (`llm_prose`, `llm_competing`, `llm_document` in `spar_horizon/eval_types/data/boundary_scaffolds.json`) with the horizon sentence (`cue`) deleted, each filled with 4 option-delay pairs; sites = every numbered duration (option delays and the scaffolds' own distractor durations) | generality, (a) |
| B3 persona | 96 | E21's `persona_user` / `persona_model` scaffolds: no duration in the text, time scale implied by the user or the system role, pre-registered interval in years; one fixed option pair for every row | (b): prompt end, labelled by the interval's geometric mean; also the fixed delay tokens (does context move them?) |

Amended 2026-11-30 (Jared): B2 reuses the E21 scaffolds instead of new hand-written prose; B3 added. Limit: all
120 scaffolds are two-option money choices.

B1 carries the lexical controls, all with the same numbers as the duration rows:
- **role:** prospective duration ("the lease runs 7 years") vs age/past ("a 7-year-old car", "founded 7 years ago");
- **unit vs duration:** equal durations in different units ("18 months" / "1.5 years", "100 weeks" / "23 months");
- **within unit:** several numbers per unit (2, 5, 20 years), so ordering can be read with the unit word held fixed;
- **non-temporal magnitudes:** "7 kilometres", "7 kilograms", "7,000 dollars" in the same slot.

Calendar years ("by 2045") are their own class, labelled as years from 2026, and reported separately (what
"now" means to the model is uncertain).

## 3. Extraction (one box run)

`extract.py`: Qwen3-8B bf16, chat template with `enable_thinking=False`, one forward pass with hidden states,
residual after block L (= `hidden_states[L]`, the fit's convention) for L in 8, 16, 24, 32. It saves the last token
of each time expression and the last input token, in fp32, with an index jsonl. B0 runs through the same script, so
its reproduction of the fit checks the conventions (token choice, layer index, rendering).

## 4. Analysis (CPU, local)

Toy reference = the saved bundle (`Manifold`: mu, U, curve), unchanged. For prompt end, a toy prompt-end curve
is fitted on B0's prompt-end states with the same recipe (`fit_manifold`, k = 4, bandwidth 0.3).

Per class and layer:
1. **Ordering:** Spearman(t-hat, log10 days) with a bootstrap CI; median |t-hat − t| in decades (rows inside the
   curve's range); share clamped at the range ends.
2. **On the curve, not just ordered:** distance to the curve in the 4-dim subspace, and the share of each state's
   centred variance inside the subspace, both against B0's distribution.
3. **Nulls:** labels shuffled within class (Spearman); 50 random 4-dim bases drawn from B0's covariance, each with
   a curve fitted on B0 the same way and then projected (do the toy curve's dims matter, or would any
   duration-correlated subspace order the text?).
4. **Lexical reading:** within-unit Spearman; |t-hat(18 months) − t-hat(1.5 years)| against the t-hat gap of one
   unit rung; R² of t from the unit word alone vs from t-hat; non-temporal magnitudes' Spearman (if they order as
   well as durations, the curve is magnitude, not time); role contrast (prospective vs age/past).
5. **Figure:** natural states in the toy curve's PC1–PC2 (and PC3) coordinates, coloured by log10 days, with the toy
   curve and its per-horizon means drawn over them; one panel per bank, L16; t-hat vs t scatter per class.

Gate before reading B1/B2: B0 horizon tokens at L16 reproduce the fit (Spearman >= 0.9). If not, the extraction
conventions differ from the fit's; stop and fix.

## 5. Predictions (written before the run)

- (a) Prose and templated durations are ordered at L16 (Spearman >= 0.8) but sit farther from the curve than B0.
  Most of the ordering comes from the unit word; within-unit ordering is weaker. Non-temporal magnitudes are partly
  ordered (shared number code). Age/past durations are ordered like prospective ones (the code is duration, not
  horizon).
- (b) Prompt end: weak (Spearman <= 0.5), because the last token has no reason to summarise a duration the
  question does not ask about.

## 6. Cost and stop rule

About 550 prompts × ~250 tokens, forward only: a few minutes on a 4090 after a ~16 GB download. Box `curve`,
cheapest NA/EU 24 GB+ offer, `just box=curve up 1h`; the job runs in tmux with a 40-minute `timeout` and a
self-stop. Expected total $0.3–0.8. The box comes down as soon as the arrays are synced; the analysis is CPU.

## 7. Files (`jared/autoresearch/curve_outside_toy/`)

- `make_banks.py`: builds B0 (from `prompt_bank/data/t0_s0/`), B1 (templates), B2 (hand-written prose in
  `prose.jsonl`); spans and labels; `--check` validates that every span is found and every label is parseable.
- `extract.py`: the box script above.
- `analyze.py`: §4; writes `REPORT.md` and the figures.
- `tests/`: span-to-token location on the real Qwen3 tokenizer (multi-token numbers, "1.5 years", "18-month",
  dates), label parsing, and the analysis on a planted curve (synthetic states on a known curve give Spearman 1,
  shuffled labels give ~0).
