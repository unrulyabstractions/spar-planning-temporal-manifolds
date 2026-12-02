# Thinking on, round 4: horizons stated without a number (2026-12-01)

Goal (Jared, after `REPORT_2026-11-30c.md`): "this is patching the unit token / magnitude of horizon. Now what about
prompts with no horizon, or implied horizons or open horizons?" $5 hard cap, autoresearch (run without a separate
approval step). Same setup as rounds 1–3: Qwen3-8B, thinking on, greedy regenerated reasoning, force-closed at the
cap, fp32 scoring, L16, T0's offset-0 pairs (24 pairs = 48 items).

## Conditions (`jared/autoresearch/implied_banks/`, built by `scratch/implied.py banks`)

The same 48 items as T0 offset 0 and the no-horizon twins (same uids, options and order), only the CONSTRAINT line
changes, so every condition pairs item by item with T0's explicit horizon.

| condition | CONSTRAINT | correct |
|---|---|---|
| explicit (T0, rounds 1–3) | "... for this time horizon: 4.05 years." (4 phrasings) | T0's |
| none (twins, round 1) | no CONSTRAINT line | none |
| implied | "... for this time horizon: until your newborn child starts kindergarten." Life event from a 9-rung ladder (crawling 0.6 y, walk 1, preschool 3, kindergarten 5, high school 14, college 22, own children 30, retires 65, grown-up grandchildren 80); per item the interior rung that keeps T0's answer with a 1.25× margin from the delays, nearest T0's horizon in log | T0's |
| vague | "... the short term." (T0 near correct) / "the long term." (far correct); ladder very short < short < long < very long | T0's |
| open | "There is no time limit, so select the option that provides the greatest benefit, however long it takes." or "... for this time horizon: open-ended." (alternating pairs) | far |

## Questions and stages (driver `box_think_steer4.sh`, under `box_genpatch_job.sh`)

1. **Behaviour.** Does the model use an implied or vague horizon like a stated one, and what does it do with none or
   an open one? Per condition: thinking-on baseline (sampled) and the greedy noop. Readouts: P(far), accuracy, forced
   rate, y paired against T0's explicit noop. What the reasoning says about the horizon (does it turn "until your
   child starts high school" into "about 14 years"? With no horizon, does it assume one?) is read from the traces
   locally; the no-horizon noop traces exist from round 1 (`~/SPAR/results/th/think/tw/L16_k4`).
2. **Mechanism.** Is an implied or vague horizon carried by the phrase's last token like the unit token, and in
   round 3's 4 directions?
   - `patch:full@horizon` with the source one rung along the phrase ladder (`--patch-source ladder`: the prompt with
     the next life event or vague phrase; only the phrase's last token is written).
   - `patch:dpc4@horizon` with round 3's T0 delta basis (fit on explicit unit tokens): do the same 4 directions carry
     an implied horizon?
   - implied only, if time: `patch:complement:dpc4@horizon` and 3 random 4-dim bases.
3. **Readout (forward passes only, no generation).** L8/L16 states at the phrase's last token and at the prompt's
   last token for: T0 fit prompts, T0 offset 0, every implied rung, every vague rung, both open phrasings, and the
   no-horizon twins. Locally: fit a probe of log₁₀ years on T0 (on round 3's 4 dpc coordinates, and ridge on the full
   state), then read the implied rungs (does the read horizon order like the life events?), vague, open, and at the
   prompt's last token the no-horizon prompts (what horizon does the model hold when none is stated?).

Order on the box: setup ~10 min, readout ~3, implied ~35, vague ~35, open ~15, implied controls ~35 ≈ 2.2 h. Box:
A100 80 GB at ~$1.0/hr; GPU deadline 3.3 h after launch, hard stop 10 min later, so at most ~$3.6 + boot.

## Code (worktree `qwen8b-steering`)

- `patching.py`: `PHRASE_LADDERS`, `ladder_stepped_horizon`, source `"ladder"`. Tests: stepping, the ends refused,
  no phrase on two ladders; on the tiny model, the ladder source's state at the phrase's last token equals the
  neighbouring phrase's own prompt's state there, and a whole-phrase span is refused (lengths differ).
- `scratch/implied.py`: `banks` (checked locally with the Qwen3-8B tokenizer: every phrase located, every row a
  valid `PromptRecord`) and `states` (smoke-tested on a tiny random model: batched states equal a direct pass).
- `box_think_steer4.sh`. Round 3's delta basis is shipped as `scratch/think3_delta_basis_L16.npz`.

## Caveats known up front

- The life-event durations are my rough values. The model's own reading of "until your child starts high school" may
  differ; the readout and the traces show what it took, and accuracy is reported against these values.
- The implied template is one phrasing (T0 has 4), so implied vs explicit mixes the phrase with the phrasing.
- Vague and open have no number, so "correct" for them is a convention (short → near, long/open → far).

## Added during the run
- Follow-up stage (`STAGES=followup`): the open noop again, after `replay_eval.py` stopped building a patch source
  for the noop, which crashed on "no time limit". Plus **newborn_age**, the implied rows with the life event as an
  age ("until your newborn child is 3 years old", same rung), noop only. It tells the newborn frame apart from the
  missing number.
