# Draft spec: horizon patching and steering with the reasoning regenerated (for approval, 2026-11-28)

Follows `REPORT_2026-11-28.md`. Under the teacher-forced replay, a ×10 rewrite of the stated horizon moves the answer
only +0.52 logits, because the replayed reasoning decides it. E14/E16/E20 regenerated the reasoning and got +5 to +29
near log-odds from an L16 phrase patch. This experiment measures tonight's arms the same way, so the patch can serve as
the baseline / ceiling for steering that it was meant to be.

## Question

With the reasoning regenerated, how much of a real horizon change (text rewrite) does each prompt-side edit carry:
1. the full L16 patch (whole state);
2. the k = 8 curve subspace of it;
3. a horizon-token steering push?
And which of them beat random controls of the same form?

## Arms

Each edit runs at both signs (source 10× longer / 10× shorter, or push ±x). All edits are prefill-only
(`steer.hooks.at_prompt`), so the edited prompt states reach the reasoning through the KV cache, as in E20.

| arm | what | runs |
|---|---|---|
| noop | regenerate unedited (noise floor) | 1 |
| patch:text | horizon ×10 / ÷10 in the prompt | 2 |
| patch:full | L16, horizon's last token through prompt end, from the ×10 / ÷10 source | 2 |
| patch:curve-displace | the same, restricted to the k = 8 curve PCs (refit with `fit.py --components 8`) | 2 |
| patch-null:k8[0..3] | the same, K = 4 random 8-dim bases from the covariance draws | 8 |
| steer caa | L12 horizon_last direction, written from the horizon to prompt end, x = ±0.4 (tonight's winner) | 2 |
| covariance[0..2] | random directions, same span and strength | 6 |
| patch:top-pc | the full patch restricted to the top 8 PCs of all L16 activations at the site | 2 |
| steer caa@horizon | L12 horizon_last direction, written on the horizon tokens only, x = ±1.6 | 2 |
| covariance[0..2] | random directions, same span and strength | 6 |

33 runs × 48 items (24 verification pairs, near_only and both, from the 178 readable).

Notation: k is a subspace's dimension; K is how many random subspaces (or directions) serve as nulls.

- **Why k = 8, not 4:** Jared's call. 2026-11-27 found no k = 4 vs 8 difference for curve steering. A patch onto
  8 dims copies more of h_src − h, so the curve arm and its nulls both rise. Tonight's k = 4 replay numbers are then
  not directly comparable, so the box also reruns the cheap replay patch arms at k = 8 (curve plus 9 nulls).
- **Why K = 4 nulls:** rank p cannot go below 1/(K + 1). So the curve arm is tested against a one-sided prediction
  interval of the K null effects (t with K − 1 df). For p < 0.05 this needs z > 3.37 at K = 3, 2.63 at K = 4 and
  2.34 at K = 5. Tonight's replay had curve ≈ +0.33 against nulls of mean ≈ 0.15 and SD ≈ 0.06 (z ≈ 3.2): K = 3
  would just miss, K = 4 would pass. The test assumes null effects are roughly normal across bases, which K = 4
  cannot check, so rank p is reported too.

## Readout, per generation

- **y after the new reasoning:** logit(far) − logit(near) at the answer slot, teacher-forcing the generated trace.
  This is the same quantity as the replay readout, so it is on tonight's scale and continuous, with more power than
  label counts. E20 used this too.
- **P(far):** chose far, from the parsed label.
- **Restates the source horizon:** whether the trace names the source's horizon (E20's `names_target`), or the
  original one.
- **Hit cap:** forced at the think cap.
- **Summary per arm:** meaning, letter and even (analyze.py's split by sign and option order), each against noop,
  with a paired bootstrap over pairs. Against the nulls of the same form: prediction-interval p (above) and rank p.
- **Noop is regenerated, not taken from the baseline:** the baseline was sampled and the arms are greedy, so arm −
  baseline would mix the edit with the decoding change. Noop's P(far) is checked against the baseline's.

## Settings

- Greedy decoding, like E20: arms then differ only by the edit. The baseline was sampled, so noop is the reference,
  not the saved baseline.
- Think cap 4096, as in the baseline. bf16 with batched generation.
- Hosting:
  - GPU: A100 80 GB. Generation is bandwidth-bound, so it is cheaper per trace than an H100 (~$1.10/hr vs $3.23/hr
    for ~1.6× speed).
  - The tonight-style driver runs under `timeout`, with the deadline set from the budget.

## Cost

- **Per trace:** baseline traces average 1834 tokens; batch 16 on an A100 40 GB took ~10 s per prompt.
- **Per run:** 48 traces at ~8 s (batch 32 on 80 GB, projected) at ~$1.10/hr: ~$0.12, or ~$0.18 with a 1.5×
  allowance for traces that run to the cap (strong pushes did in the 2026-11-25 gencheck).
- **Fixed:** boot, re-extraction and fits (L12/L16, curve at k = 8), model load, source forwards, scoring pass and the
  k = 8 replay patch arms: ~$0.65.

| what it checks | arm | runs | nominal | with allowance |
|---|---|---|---|---|
| setup | boot, re-extract and fit, model load, source forwards, scoring, k = 8 replay arms | — | $0.65 | $0.65 |
| reference | noop | 1 | $0.12 | $0.18 |
| ceiling | patch:text | 2 | $0.23 | $0.35 |
| patch baseline | patch:full | 2 | $0.23 | $0.35 |
| curve claim | patch:curve-displace k = 8 | 2 | $0.23 | $0.35 |
| | patch-null:k8, K = 4 | 8 | $0.94 | $1.41 |
| | patch:top-pc k = 8 | 2 | $0.23 | $0.35 |
| steering, wide span | steer caa from_horizon x ±0.4 | 2 | $0.23 | $0.35 |
| | covariance, K = 3 | 6 | $0.70 | $1.06 |
| steering, horizon tokens | steer caa horizon x ±1.6 | 2 | $0.23 | $0.35 |
| | covariance, K = 3 | 6 | $0.70 | $1.06 |
| **total** | | **33** | **~$4.50** | **~$6.45** |

- **Budget:** $8 hard cap for the session (Jared, 2026-11-28). `.env`'s `BUDGET_USD` must rise to match.
- **Pilot first:** time one batch of noop and patch:full, then fix the deadline from the measured speed.
- **Priority order if time runs short:** noop, text, full, curve, its nulls; then wide-span steering and its nulls; then top-pc, horizon-token steering and its nulls.

## Code to add (evaluation/, ~150 lines + tests)

1. **gencheck accepts patch arms.**
   - Build `patch:full`, `patch:<method>` and `patch-null:k{k}[i]` with `EditFactory.make` (it already does).
   - Call `edit.prepare(rep, items, span, layer)` before generating.
   - Pass `rows` to `steering(...)`.
   - Map the span through `patching.PATCH_SPANS` for `at_prompt`.
2. **Scoring pass.** For each generated trace, teacher-force it with the edit applied as during generation, and read
   y at the answer slot. Reuse `Replayer` with the generated reasoning in place of the baseline's.
3. **Restates-horizon check**, and `--gen-greedy`.
4. **Prediction-interval p** in the analysis: one-sided t with K − 1 df against the null arms' effects, next to rank p.
5. **Box driver:** fit the curve with `--components 8`, and run the replay patch arms at k = 8 before generating.
   Add `patch:top-pc` (basis = top 8 PCs of the site's L16 activations, via `patching.orthonormal_rows`) and the `steer caa` arm on span `horizon`.
6. **Tests** on the tiny random Qwen3 with the real tokenizer (as `test_patching.py`):
   - the patch changes only prefill states at the aligned tokens;
   - decades = 0 gives noop's tokens exactly (greedy);
   - the scoring pass matches the replay when the trace is the baseline's.

## Decided (Jared, 2026-11-28)

- Run settings (2026-11-28, after the A100 fp32 speed check): TF32 matmuls for the fp32 passes (calibrate, the k = 8
  replay, the scoring pass), since true fp32 is ~3.4x slower on an A100 than last night's H100; the k = 8 replay
  uses the same 4 null bases as generation (not 9); generation in one batch of 48. Revised estimate at $1.18/hr:
  ~$5.70 nominal, ~$7.85 worst case; the box's GPU deadline is 5.75 h after renting, arms dropping last-first.
  Driver: `box_genpatch.sh`.

- Budget $8. Steering arm kept. Donor ×10 / ÷10 in the same unit. Curve subspace k = 8 with K = 4 nulls.
- Added: CAA on the horizon tokens only, and the top-8-PC control. Both run last.
