# Thinking on: steering that survives the reasoning (draft for approval, 2026-11-29)

Goal (Jared): thinking on is the question that matters. Find whether, and how, a horizon steer moves the regenerated
answer of Qwen3-8B on T0. Budget $8 (A100 80 GB, ~$1.06/hr: about 7 h with margin). Choices made: steering first,
plus the cheap mechanism arms, plus a layer sweep; no-horizon prompts included. Driver: `box_think_steer.sh`.

## Why (from `REPORT_2026-11-29b.md` and its traces)

Thinking on, the reasoning restates the horizon, and the answer follows what it restates. In the gencheck rows
(`names_source`, 48 items per arm): the text edit and the full L16 unit patch make the reasoning name the source
horizon ("1.79 decades") in 48/48 traces on both pair sets, and move y by +5 to +6. Every curve arm (k4 / k8,
steering or patch) does so in 0/48 (k8 patch −: 13/48) and leaves the answer where it was (held out: k4 patch +0.34,
inside random bases). So an edit to the prompt's horizon states only counts if it changes the word the reasoning
reads back; the 4-dim curve does not, and the full state (which holds the token's identity) does.

Two ways a steer can still work thinking on, both untested:
1. Keep the steer on while the model reasons (every generated token, not just the prompt), so the restated horizon
   is steered too.
2. Give the reasoning nothing to restate: prompts with no stated horizon, where the model infers one.

## Arms (gencheck: greedy, regenerated reasoning, force-closed at the cap, fp32 scoring; 24 pairs = 48 items)

| # | set | arms | what it answers |
|---|---|---|---|
| S | T0 verification, offsets 0 and 1 (96 items), L16 | curve k4, curve k8, caa, each `@from_horizon_on` (horizon → prompt end, and every generated token) | does steering through the reasoning move the answer? |
| T | no-horizon twins, offset 0 (48 items), L16 | curve k4 and caa, `@after_options_on` (after the options + reasoning) and `@after_options` (prompt only) | can a steer set the horizon when none is stated? |
| N | as S / T, offset 0 | 6 nulls for each S / T arm whose effect has a CI above 0 on all and on natural traces: shuffled-label refits (curves), covariance directions (caa), same span | is it the curve / CAA direction or any push? |
| M | T0 offset 0, L16 | `patch:full@horizon` (the unit token alone), `patch:complement:curve-displace` (full minus the k4 subspace) | is the restated word read from the unit token, and from outside the curve? |
| L | T0 offset 0, L8 / L24 / L32 | `patch:full`, `patch:curve-displace` (k4), curve k4 `@from_horizon_on` | at which layers does the full patch still work, and does a curve fitted there survive the reasoning? |

Every arm reports y (odd part, all traces and natural-only), P(far), and how often the reasoning names the source
horizon (`names_source`; for T: the horizon it names, if any).

**No-horizon twins**: the 200 verification prompts with the CONSTRAINT line removed (same options, `pair_id` and
order swap), as a bank of their own (`prompt_bank/data/t0_s0_nohorizon/`) with its own thinking-on baseline run
(200 prompts, ~20 min). The 29 original no-horizon prompts are singletons (no order-swapped partner), too few and
unbalanced to read; they stay out. Readout: the odd part of y under ±1 decade (curve) / ±x (caa); no switch point
(no horizon to move), so Δlog10 H* is not reported for T.

## Code (all in this worktree; tests for each)

1. `steer/hooks.py`: `any_of(*positions)`, a positions callable that edits where any of its parts does (here: the
   horizon span in the prefill, or a generated token).
2. `replay_eval.py`: write span `from_horizon_on` (generation: `at_prompt(from_horizon) ∪ generated`; scoring: the
   horizon's first token to the end of prompt + reasoning); patches refuse it.
3. `parse_gen_arm`: `shuffled:<method>[i]` (a shuffled-label refit, as the replay's), and `compare_to_nulls` ranking
   `curve-displace@span` against `shuffled:curve-displace@span` (today it matches the family to the arm name with
   its `@span`, so a span-suffixed arm would find no null).
4. `patching.py`: `patch:complement:<method>`, the full patch minus the method's subspace (with the subspace patch
   it sums to the full patch: test).
5. `make_nohorizon_twins.py` (prompt_bank) and an items-stage switch to keep `no_horizon` items; the analysis treats a
   missing horizon as no switch point.
6. Driver `box_think_steer.sh`, run under `box_genpatch_job.sh` (GPU deadline + self-stop at the hard cap).

## Order and cost (A100, 4.3 min per arm sign at 48 items)

setup 35 min (download; extract L8/16/24/32; k4, k8 and caa fits per layer; draws; the twins' baseline) → S 65 →
T 40 → N up to 110 (two arms × 6 nulls; none if no arm passes) → M 20 → L 80. About 5.8 h, ~$6.1, all of it
under a hard self-stop at $7.5 (the stages run in this order, so a stop cuts the layer sweep first).

## Not in scope

More pair sets for the layer sweep (one set, no nulls: a first look); steering only the generated tokens that
restate the horizon (needs online detection); strength sweeps; the eval-type banks thinking on.

## Decisions (Jared, 2026-11-29)

- Steer every generated token (the `_on` spans); detecting the reasoning's restatement of the horizon is not in scope.
- The twins are steered after their option lines (`after_options`, `after_options_on`: from the line after the
  last option through the prompt, and the reasoning for `_on`), so the options' delays are never edited in the
  prompt. In the reasoning every token is steered, restated delays included (as in S).
- Budget $8; GPU deadline and hard self-stop set from the rented box's real $/hr at launch, hard stop under $7.5.
