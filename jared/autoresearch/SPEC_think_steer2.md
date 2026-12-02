# Thinking on, round 2: mechanism, weaker steers, early-reasoning steers (draft for approval, 2026-11-30)

Goal (Jared): with $5 and ~4-5 h, follow up `REPORT_2026-11-30.md`. Qwen3-8B, T0 verification offset 0 (24 pairs =
48 items), L16, greedy regenerated reasoning, force-closed at the cap, fp32 scoring (`--tf32`), unit-rung sources.
Order (Jared: mechanism first): M → W → E → N; the hard self-stop cuts from the end.

## Why

Steering every reasoning token at the calibrated strength (curve 1 decade, CAA x 0.2) loops the reasoning to the
cap on the + side (71-100% forced), and a forced answer reads ~4 logits farther by itself, so S was unreadable.
The full L16 unit patch moves the answer (+6.3) by changing the unit the reasoning restates; the 4-dim curve does not.

## Arms (all T0 offset 0, L16)

| # | arms | what it answers |
|---|---|---|
| M | `patch:full@horizon` (the unit token alone), `patch:complement:curve-displace` (full patch minus the k4 subspace, over `from_horizon`) | is the restated unit read from the unit token itself, and does the full patch still work without the curve's 4 dims? |
| W | curve k4 and CAA `@from_horizon_on` at 1/4 and 1/2 strength (curve 0.25 / 0.5 decade, CAA x 0.05 / 0.1), one out dir per strength | is there a strength where the reasoning still closes (forced near the noop's 23%) and + vs − reads apart? |
| E | curve k4 and CAA at full strength, steered from the horizon through the prompt and the **first N generated tokens** only, N = 64 and 256 (new span `from_horizon_on:<N>`) | can an early push set the course of the reasoning without breaking it? |
| N | 6 nulls (shuffled-label refits for the curve, covariance directions for CAA; same span and strength) for at most 2 W/E arms whose odd-y CI is above 0 on all **and** on natural traces | is it the direction, or any push of that size? |

Per arm, as in the last report: odd y on all and natural traces with pair-bootstrap CIs, P(far), forced rate,
`names_source`, plus (new) the paired y shift on items natural in both the arm and the noop, per sign, which is
what separated direction from damage last time.

Reuse from box th (pushed into `/workspace/results/think2/`): the offset-0 items, calibration and the noop traces,
so no items stage and no noop regeneration. `patch:full` at L16 is not rerun (+6.34, report of 2026-11-30).

## Code (worktree `qwen8b-steering`; tests for each)

1. `steer/hooks.py`: `from_prompt_index(starts, stops=None)`: with stops, row i is edited at prompt-token indices
   `[starts[i], stops[i])` in every pass (prefill, decode, force-close continuation), counted without padding.
2. `replay_eval.py`: span `from_horizon_on:<N>`: generation stops = prompt length + N; scoring
   (`Replayer.span_tokens`) edits the horizon's first token to `min(seq_len, prompt_len + N)`. Patches refuse it.
   Tests: the prefill/decode masks stop after N generated tokens, and the replay edits exactly those tokens.
3. Driver `box_think_steer2.sh` under `box_genpatch_job.sh`. Setup: download, extract L16 only, k4 + CAA fits,
   draws. The gate treats an arm with no natural items as a fail (the last gate crashed on that).

## Cost (A100 SXM4 80 GB, ~$1.25/hr; 4.5 min per arm sign at 48 items)

setup ~15 min → M 18 → W 36 → E 36 → N up to 108 (2 arms × 6 nulls × 2 signs). About 3.6 h if every stage runs,
~$4.6 with vast's ~4%. GPU deadline and hard self-stop are set from the rented box's real $/hr so the box stops at
$4.8 at most; N is what gets cut. Data comes off with `vastai copy` even if the box is stopped.

## Not in scope

Offset 1 (held-out pair set) for W/E; steering only the reasoning's restated horizon tokens; the full-patch rank
sweep; other layers.
