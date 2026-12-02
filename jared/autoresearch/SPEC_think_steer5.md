# Thinking on, round 5: is there one shared horizon direction you can push along?

Asked 2026-12-01 after round 4 (`REPORT_2026-12-01.md`): the phrase patch's changes share no subspace with each other
or with numbers. Yet probes trained on numbers read phrases in order. Is that shared read-out direction causal?

**Direction.** `trend`: the covariance of the L16 state at the unit token with log10 years, over T0's 192 extraction
prompts (round 4's `states.npz`; no verification item), unit-normalized (`scratch/shared_direction.py fit` →
`scratch/trend_L16.npz`). It orders held-out explicit horizons (Spearman 0.92), the life-event rungs (0.95) and the
vague rungs (0.80). An explicit unit step moves the state about 10 units of norm along it (0.4 decade). The full
patch between neighbouring phrases moves it 25–82 in all directions. The mean state norm is 86.

**Push.** h + x · typical_norm · u at the horizon's **last token only** (new write span `horizon_last`, where the
patch writes), in the prefill. x = 0.3 and 1.0 bracket the size of the phrase patch. Nulls:
`covariance[0]`, `covariance[1]` (shared draws, covariance-matched random directions) at the same span and x.

**Stages** (`box_think_steer5.sh`, L16, T0 offset 0, 24 pairs; every noop reused):
1. **X, explicit gate:** trend and 2 nulls at x = 1.0 on T0 (the unit token); at x = 0.3 only if 1.0 fails.
2. **Gate** (`shared_direction.py gate`): the largest x where trend's odd y has a 95% pair-bootstrap CI above 0 and
   exceeds both nulls' |odd y|. With none, stop: a direction that doesn't move numbers says nothing about phrases.
3. **P, phrases:** trend and 2 nulls at that x on implied and vague (the phrase's last token), round 4's noops.

**Reading.** The interesting outcome is that trend moves explicit and also moves phrases, beyond nulls: then there is
a shared causal horizon direction, which differs from the patch subspaces. If it moves explicit but not phrases, the
shared direction is read-out only for phrases. Prior: weak. Round 3's meandelta (a fixed offset at the unit token)
gave only +0.82, and no additive steer with thinking on has beaten its nulls.

**Budget.** What's left of round 4's $5: $2.65, a hard cap. About 2.1 h on an A100 80 GB at ~$1/hr, enforced on the
box (GPU deadline + hard stop under `box_genpatch_job.sh`). If the gate fails, the P stage is skipped (~1.2 h).
**Caveat.** 2 nulls per strength make a weak rank test (p ≥ 1/3), which is all the budget allows. The gate requires
the trend effect to beat both nulls and to have a CI above 0.
