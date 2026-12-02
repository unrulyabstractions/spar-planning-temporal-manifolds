# Overnight 2026-11-29: does steering along the horizon curve work in the pipeline?

Goal (Jared, 2026-11-29): evidence for or against steering effectiveness on the T0 bank, with the horizon curve at
k = 8 and k = 4; if it beats noise, a small benchmark on other eval prompt types. Budget $6, plus $4-5 more if the
signal is promising and more data would make it clear. Driver: `box_steer_overnight.sh`.

## Why this design (from `REPORT_2026-11-29.md`)

- With thinking on and the reasoning regenerated, no L16 patch moved the answer (full +0.25, curve +0.21 inside its
  nulls) while the text edit moved it +4.28. The x10 sources change the number of digit tokens, so only the unit token
  and the text after it could be patched; the digits kept their states at every layer, and the regenerated reasoning
  restates the number. E14/E20's whole-phrase patches at the same layer did flip answers.
- So every source here is the unit one rung up or down (`--patch-source unit`: "7 years" -> "7 decades" x10 /
  "7 months" /12). Every unit is one Qwen3 token: source and target differ in the unit token only, and the patch span
  (that token through the prompt end) covers every token that differs. Tested: at the prompt end a full unit patch
  reads out exactly as the text edit (`test_full_unit_patch_reads_out_as_the_text_edit_at_the_prompt_end`).
- Thinking off first: the answer follows "I choose:" with nothing in between, so teacher-forced replay reads the
  decision the model would generate, and the pipeline's full null machinery is cheap. The fits carry over unchanged:
  the thinking-off input is the thinking-on prompt plus `<think>\n\n</think>\n\n`, so the horizon tokens' states are
  the same. A 2026-11 exp0 run shows thinking-off choices follow the horizon (P(far) 0.03 a decade below the far
  delay, 0.58 at it, 0.80 a decade above).

## Arms

| phase | readout | arms | nulls |
|---|---|---|---|
| A off | replay, all verification items | curve-displace steering (1 decade along the curve, L16, horizon to prompt end), caa | shuffled-label refits (curves), isotropic / covariance / real_diff (caa), in_span; K = 12 |
| A off | same | patch:text, patch:full, patch:curve-displace (k8 and k4 dirs) | patch-null:k8 / k4, 12 random bases each |
| C off | replay, 6 eval types x 100 rows (base + swap) | as A, k8 | as A |
| B on | gencheck: greedy regenerated reasoning, force-closed at the cap, 24 pairs | patch:text, patch:full, patch:curve-displace k8 and k4 | 6 random bases each |

Gate for C: a curve arm (steering or subspace patch, either k) with stat > 0 and prediction-interval p < 0.05 against
every null family it is ranked against. Thinking-on arms are also reported on naturally closed traces only
(`gencheck_results(natural_only=True)`).

## Not in scope

Layer sweeps (the morning report's layer story was the digits); CAA-at-horizon confirmation; conversation-rendered
types (system_prompt, multiturn_analyst: patches need a plain prompt); prose_natural (no CONSTRAINT line to rewrite).
