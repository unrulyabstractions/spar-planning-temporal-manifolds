# Plato's Key results: the horizon manifold across models, and zero-shot steering (runs 2-5, 2026-12-03 to 06)

Spec: `PlatoKeySpec.md` (run 3: §9). Code: `plato/` (tests: `tests/test_plato.py`). Write-up page: https://claude.ai/artifact/RZ7xD9S5KPPGGQAvcE9BLN (may not open for teammates; everything in it is in this file).

**Raw outputs (shared):** HF dataset [`JaredE-D/spar-bridge-plato`](https://huggingface.co/datasets/JaredE-D/spar-bridge-plato) (public), folder `jared_bridge_plato/` (`plato/run3, run4, run5: analysis.json and logs; per-model states stay on Jared's machine`), with `SHA256SUMS` and a README giving each run's commit.

# Run 5 (2026-12-06): the B1 swap ranked among 200 random and 200 shuffled keys (pre-registered, `PlatoKeySpec.md` §11)

**Data:** `SPAR/results/plato6/plato6/` (box `plato6`, A100 80 GB, 07:28-11:44 UTC, every step exit 0; copied off
the stopped disk; cost $5.13 of the $8 cap). Analysis: the box's `analysis.json` (`plato.analyze --skip-a3`).
Source Qwen3-8B, 236 S items over 48 horizons per unit. Mapped and self-swap shifts reproduce runs 3 and 4 to two
decimals (re-extracted, re-keyed).

**Why:** a single random and a single shuffled key say nothing about where the mapped key ranks among keys, and
the horizon recheck showed Gemma 4's run 3 headline did not beat its one random key by horizon (28/48, p = 0.2).

## Scored by §11 (pass: p = (1 + #null ≥ mapped)/(1 + 200) < 0.01 against both families; include: self-swap ≥ 1.0)

Shifts are mean donor-signed logits. "Null 99th" is the 99th percentile of the 200 keys' mean shifts (random /
shuffled). "Moves" is the §11 side test (mapped shift averaged per horizon, one-sided sign test; reported, not a
pass condition).

| unit | self | mapped | share of self | null 99th (rand / shuf) | p (both) | §11 | moves |
|---|---:|---:|---:|---:|---:|---|---|
| Gemma 4 31B chat | 8.83 | 7.53 | 85% | 2.07 / 4.05 | 0.005 | pass | 29/48, p 0.10 |
| Qwen3-14B text | 6.35 | 4.03 | 63% | −0.90 / −1.07 | 0.005 | pass | 34/48, p 0.003 |
| gemma-2-9b chat | 6.39 | 4.04 | 63% | −0.07 / −0.16 | 0.005 | pass | 33/48, p 0.007 |
| phi-4 text | 2.36 | 1.96 | 83% | 0.30 / 0.25 | 0.005 | pass | 37/48, p 1e-4 |
| phi-4 chat | 3.59 | 1.57 | 44% | −0.11 / 0.22 | 0.005 | pass | 33/48, p 0.007 |
| Mistral-7B text | 4.39 | 1.67 | 38% | −0.13 / −0.07 | 0.005 | pass | 39/48, p 8e-6 |
| Qwen3-14B chat | 6.35 | 1.00 | 16% | −1.05 / −0.91 | 0.005 | pass | 25/48, p 0.4 |
| gemma-2-9b text | 1.05 | 0.31 | 29% | 0.10 / 0.10 | 0.005 | pass | 29/48, p 0.10 |
| granite-3.3 text | 1.60 | 0.02 | 2% | −0.43 / −0.44 | 0.005 | pass | 30/48, p 0.04 |
| granite-3.3 chat | 1.90 | −0.68 | −36% | −0.41 / 0.10 | 0.73 / 0.68 | fail | 20/48, p 0.9 |

**Headline in §11.2's form:** 6 of the 7 cross-family units included in run 4 pass (all but granite chat); Gemma 4
chat passes; Qwen3-14B passes 2 of 2 (within family, reported apart). Every passing unit's mapped key is above all
200 draws of each null family (p = 0.005 is the floor at K = 200). The pass threshold, 0.01 per unit, is not
corrected for the 10 units, but the floor also meets Bonferroni at α = 0.05 (0.05 / 10 = 0.005), so no verdict
changes.

**§11.2's labels.** §11.2 reports a unit that passes but does not move the answer by horizon (side test p < 0.01) as
"the key carries horizon pairing, the swap does not transfer". By that rule:

| label (pre-registered) | units | share of own swap |
|---|---|---:|
| passes and transfers | phi-4 text, Mistral-7B text, gemma-2-9b chat, phi-4 chat; Qwen3-14B text (within family) | 83%, 38%, 63%, 44%; 63% |
| carries horizon pairing, the swap does not transfer | **Gemma 4 31B chat**, gemma-2-9b text, granite-3.3 text; Qwen3-14B chat (within family) | 85%, 29%, 2%; 16% |
| fails | granite-3.3 chat | −36% |

So, as pre-registered, the swap transfers into 3 models from 3 other developers (gemma-2-9b from Google, phi-4 from
Microsoft, Mistral-7B from Mistral) and into Qwen3-14B. granite (IBM) does not take it; neither did Olmo (AI2) in
run 3. Gemma 4 chat is "carries pairing, does not transfer".

**Exploratory readings (after the pre-registered labels, not instead of them):**
- **Beating the null keys is not the same as moving the answer towards the donor.** In Qwen3-14B and granite the
  null keys push the answer *away* from the donor on average (99th percentiles below zero), so a mapped key that does
  nothing outranks all of them. granite text passes with a 0.02-logit shift. That is why the "moves" label matters.
- **Gemma 4 may be a transfer the sign test cannot see.** Its mapped swap carries 85% of its own swap, and the own
  swap itself moves the answer towards the donor in only 32/48 horizons, so a faithful transfer can't do much
  better than the mapped key's 29/48. The mapped and own swaps correlate per horizon at r = 0.99 (next section).
  This argument was made after seeing the result.
- An earlier version of this section listed the transferring units with a "≥ 38% of the own swap" cutoff. That cutoff
  equals Mistral's share, so it was chosen after the fact; it is dropped, and the shares are listed per unit above.

## Does the mapped swap reproduce the recipient's own swap? (exploratory, not pre-registered)

Per-item Pearson r between each arm's donor-signed shift and the recipient's self-swap shift, on the 236 items.
The null keys' r is the median / max over each family's 200 keys.

| unit | mapped r | random keys (median / max) | shuffled keys (median / max) |
|---|---:|---:|---:|
| Gemma 4 31B chat | 0.98 | 0.44 / 0.51 | 0.49 / 0.82 |
| Qwen3-14B text | 0.93 | 0.59 / 0.69 | 0.61 / 0.71 |
| phi-4 text | 0.92 | 0.79 / 0.86 | 0.78 / 0.85 |
| phi-4 chat | 0.85 | 0.51 / 0.62 | 0.51 / 0.75 |
| gemma-2-9b chat | 0.84 | 0.69 / 0.81 | 0.70 / 0.77 |
| gemma-2-9b text | 0.84 | 0.43 / 0.48 | 0.43 / 0.49 |
| Qwen3-14B chat | 0.83 | 0.56 / 0.67 | 0.58 / 0.68 |
| Mistral-7B text | 0.69 | 0.15 / 0.24 | 0.16 / 0.25 |
| granite-3.3 text | 0.63 | 0.42 / 0.54 | 0.42 / 0.53 |
| granite-3.3 chat | 0.53 | 0.46 / 0.59 | 0.46 / 0.77 |

- The mapped key's r is above every null key's in 9 of 10 units (not granite chat); the margin is wide for Gemma 4,
  Qwen3-14B text, Mistral and gemma-2 text, and thin for phi-4 text (0.92 against 0.86) and gemma-2 chat (0.84
  against 0.81).
- **Caveat on this measure:** null keys already correlate 0.15-0.8 with the own swap, because any replacement at the
  horizon token damages some items more than others. So the correlation partly measures item susceptibility, not
  horizon content. It is strongest as evidence where the null r is low (Gemma 4, Mistral, gemma-2 text).
- Gemma 4: the mapped swap tracks the own swap per horizon too (r = 0.99), including the horizons where the own swap
  goes the wrong way. That is why its horizon sign test fails while its rank test and correlation are the strongest.

## For the report

"A horizon state taken from Qwen3-8B, mapped by a key fitted without horizon data, ranked above all 200 random and
200 shuffled keys in 6 of 7 pre-registered cross-family units and in Gemma 4 31B chat. By the pre-registered rule,
the swap transferred (moved the answer towards the donor horizon) in 3 models from 3 other developers: gemma-2-9b
(Google), phi-4 (Microsoft) and Mistral-7B (Mistral), at 38-83% of each model's own swap, and in Qwen3-14B. In Gemma 4
the key carried horizon pairing (85% of the own swap) but the swap did not pass the pre-registered transfer test.
granite (IBM) and Olmo (AI2) did not take it. Null keys can push the answer away from the donor, so the rank test
alone overstates transfer."
Do not say "universal" or "all models".

# Run 4 (2026-12-06): the B1 swap into four more developers' models (pre-registered, `PlatoKeySpec.md` §10)

**Data:** `SPAR/results/plato5/plato5/` (box `plato5`, A100 80 GB, 02:54-03:48 UTC, all 16 GPU steps exit 0).
Analysis: the box's `analysis.json` / `analysis_log.txt` (`plato.analyze --skip-a3`, the §10.6 command). Source
Qwen3-8B; 236 S items with a donor per unit.

## B1, scored by §10.3-10.4 (pass: p < 0.01 against both controls; include: self-swap ≥ 1.0 logit)

| recipient | key | self-swap | mapped | random key | shuffled key | fraction of self | included | passes |
|---|---|---:|---:|---:|---:|---:|---|---|
| phi-4 | text | 2.36 | 1.96 | -0.05 | 0.04 | 0.83 | yes | yes |
| phi-4 | chat | 3.59 | 1.57 | -0.70 | -0.09 | 0.44 | yes | yes |
| gemma-2-9b-it | chat | 6.39 | 4.04 | -0.14 | -1.16 | 0.63 | yes | yes |
| gemma-2-9b-it | text | 1.05 | 0.31 | 0.09 | 0.08 | 0.29 | yes (barely) | yes |
| Mistral-7B-v0.3 | text | 4.39 | 1.67 | -0.25 | -0.09 | 0.38 | yes | yes |
| Mistral-7B-v0.3 | chat | 0.07 | -0.08 | -0.02 | 0.00 | — | **no** | (no) |
| granite-3.3-8b | text | 1.60 | 0.02 | -0.66 | -0.64 | 0.02 | yes | yes, see below |
| granite-3.3-8b | chat | 1.90 | -0.68 | -0.61 | -0.52 | -0.36 | yes | **no** |
| *Qwen3-14B (within family)* | text | 6.35 | 4.03 | -2.02 | -1.77 | 0.63 | yes | yes |
| *Qwen3-14B (within family)* | chat | 6.35 | 1.00 | -1.62 | -2.01 | 0.16 | yes | yes |

Shifts are mean donor-signed logit shifts. All passing p-values are below 1e-6.

**Headline (the pre-registered tally): 6 of 7 included cross-family units pass**. Every cross-family recipient
passes with at least one key. Mistral's chat unit is excluded: its own swap doesn't move it (0.07 logit).

**Read the magnitudes, not just the tally.** The rule tests the mapped swap against the controls item by item. It
does not require that the mapped swap move the answer much.
- **Large transfers:** phi-4 text (83% of its own swap), gemma-2 chat (63%), phi-4 chat (44%), Mistral text (38%).
- **Small transfers:** gemma-2 text moves 0.31 logit, on a self-swap that only just clears inclusion (1.05).
- **Granite text passes only because both controls push the answer away from the donor** (-0.66 and -0.64). The
  mapped swap itself moves it 0.02 logit. Report this unit as "passes the rule, no transfer". The defensible count is
  then 5 of 7 with a real effect.
- **Controls with negative shifts** (Qwen3-14B, granite, gemma-2 chat's shuffled key): a swap with a wrong key
  pushes the answer away from the donor's side, which makes the rule easier to pass. Run 3's Gemma 4 chat unit is
  not affected: its controls were positive (random key +1.35, shuffled key +0.75; plato4 `analysis.json`), so it
  passed against stricter controls.

## Recheck by horizon (2026-12-06, exploratory, not pre-registered)

The §5 test compares items, but the 236 items share 48 horizons, so they aren't independent. Averaging each unit's
mapped-minus-control difference within each horizon gives the number of horizons the mapped swap wins (one-sided
sign test):

| unit | vs random key | vs shuffled key |
|---|---|---|
| phi-4 text | 48/48, 4e-15 | 48/48, 4e-15 |
| phi-4 chat | 40/48, 2e-6 | 38/48, 3e-5 |
| gemma-2 chat | 43/48, 7e-9 | 45/48, 7e-11 |
| gemma-2 text | 34/48, 2e-3 | 34/48, 2e-3 |
| Mistral text | 47/48, 2e-13 | 45/48, 7e-11 |
| granite text | 46/48, 4e-12 | 47/48, 7e-15 |
| granite chat | 20/48, 0.8 | 12/48, 1.0 |
| Qwen3-14B text / chat | 46/48, 4e-12 / 37/48, 5e-5 | 47/48, 2e-13 / 42/48, 1e-8 |
| **Gemma 4 31B chat (run 3)** | **28/48, 0.2** | 35/48, 1e-3 |
| Olmo-32B text (run 3, excluded) | 27/48, 0.03 | 33/48, 2e-5 |

- Every run 4 unit that passed item by item still passes by horizon.
- **Run 3's Gemma 4 chat headline does not pass against its random key by horizon.** That random key itself moved
  Gemma 4 +1.35 logits.
- Both §5 controls are a single draw each. Run 5 (§11) ranks the mapped key among 200 random and 200 shuffled keys.

## A2 on run 4's six models (15 pairs; §10.1 tests)

The partial test passes for 3 of 15 pairs at p < 0.01, and all three involve granite (with Mistral, Qwen3-14B and
Qwen3-8B). This repeats run 3, where all 7 passing pairs involved granite. Raw RSA ρ ranges from 0.63 to 0.90.
There is still no evidence of shared horizon structure beyond log h and unit words, outside granite. As in run 3,
the test's power is low (§10.1).

# Run 3 (2026-12-05): 7 more families, a chat-anchor key, a second steering target

**Data:** `SPAR/results/plato4/` (16 models, 3 steering folders). Analysis: `analysis.json` and
`analysis_log_local.txt`, from `python -m plato.analyze SPAR/results/plato4 --a3-nulls 100` on a laptop CPU.
The box's own analysis (`analysis_log.txt`) stopped at A3 on an Apertus float16 overflow (see Caveats).

## Answers

1. **log10 horizon is linearly decodable in all 16 models, from 8 developers (A1); raw RSA between models is high,
   but the partial test finds no shared structure beyond log h and unit words, except in pairs with granite.**
   (Reworded 2026-12-09; this line first read "the horizon manifold holds in every one of 16 models". A1 shows log h
   is decodable, which is expected when the horizon is stated in the prompt; it does not show a shared manifold.)
   - New families: Llama-3.1-8B, Olmo-3-7B, Olmo-3.1-32B, phi-4, Mistral-7B-v0.3, granite-3.3-8B, SmolLM3-3B,
     Apertus-8B, Falcon3-10B. Re-extracted: Qwen3 1.7/4/8/14B, Qwen3.5-2B, Gemma-2-9B, Gemma 4 31B.
   - A1: a probe reads log10 horizon at pre-label with held-out R² 0.97-0.99 in every model; on implied-horizon
     rows it gives rho 0.54-0.91.
   - A2: all 120 model pairs have raw RSA rho 0.32-0.91 (median 0.67), every one above its
     99th-percentile null (at most 0.22), p ≤ 0.001.
     *Superseded (2026-12-09):* this null is passed by any two models that both read out log h (`PlatoKeySpec.md`
     §10.1). §10.1's partial test finds no shared horizon structure beyond log h and unit words, except in pairs
     with granite (run 3 and run 4 A2).
2. **Zero-shot readout through a key works only within Qwen3.**
   - Text key (Plato's Key, run 2's anchors): A3 passes for Qwen3-1.7B, 4B and 14B; it fails for Qwen3.5-2B and all
     11 models of other families.
   - A key fit on horizon prompts reads 0.67-0.97 everywhere, so a map exists; generic anchors don't find it.
3. **The chat key matches prompts better but erases the horizon.**
   - The pre-registered rule (held-out prompt retrieval) chose a ridge linear map every time, never a rotation:
     retrieval 0.76-0.93 at the last token.
   - A3 through it fails for all 15 models, Qwen3 included (Qwen3-14B: rho -0.02 against 0.94 with the text key).
     Every model decodes to about the same horizon (MAE 2.2-2.9 decades at rho near 0): the ridge map keeps the
     directions that vary across generic prompts and squashes the horizon direction, which barely varies there.
4. **Steering, Qwen3-8B source, zero-shot:**
   - **The swap at the horizon token (B1) transfers, and the chat key makes it stronger on Gemma 4:** 85% of
     Gemma's own swap (run 2's text key: 53%), p = 4e-4 against random keys, 2e-9 against shuffled keys.
   - **Olmo-3.1-32B barely separates horizons** (its own long-minus-short contrast is 0.52 logits; Gemma's is 3.25).
     The text-key swap gets 46% of Olmo's own but misses the pre-registered bar against random keys (p = 0.07).
     The chat key's rule picked a depth where even Olmo's own swap does nothing.
   - **Adding the mapped direction (B2-B4) fails on both recipients with both keys.** One of 18 tests passes
     nominally (Olmo, chat key, B4 at layer 35: slope +0.044 against a null max of +0.043, p = 1/21), about what
     chance gives in 18 tests. The chat key's direction mostly pushes the wrong way, on Olmo strongly
     (B2 layer 40: -8x Olmo's contrast at dose +4).
   - The recipients' own directions do steer: Gemma at layer 38 on all three prompt types (+1.2, +0.9, +1.5x its
     contrast); Olmo mainly on no-horizon prompts (+1.9x).

## A3: zero-shot decoding into Qwen3-8B (depth 0.55, 100 random keys)

Pass rule (§5): rho above every random key, p < 0.01. Random keys are scored as random readout directions, the
same distribution (`analyze.random_key_rhos`; tested against drawn keys).

| Model | Text key rho | Best random | Chat key rho | Best random | Horizon-fit ceiling |
|---|---|---|---|---|---|
| **Qwen3-14B** | **0.94** | 0.77 | -0.02 | 0.70 | 0.97 |
| **Qwen3-4B** | **0.89** | 0.73 | 0.06 | 0.66 | 0.94 |
| **Qwen3-1.7B** | **0.76** | 0.71 | 0.07 | 0.78 | 0.95 |
| Qwen3.5-2B | 0.77 | 0.85 | 0.55 | 0.86 | 0.82 |
| Olmo-3-7B | 0.59 | 0.79 | -0.13 | 0.83 | 0.95 |
| Mistral-7B | 0.52 | 0.77 | 0.18 | 0.73 | 0.90 |
| Falcon3-10B | 0.50 | 0.68 | 0.27 | 0.71 | 0.88 |
| Gemma 4 31B | 0.47 | 0.63 | -0.18 | 0.75 | 0.89 |
| phi-4 | 0.45 | 0.67 | 0.02 | 0.72 | 0.81 |
| Apertus-8B | 0.29 | 0.70 | -0.00 | 0.74 | 0.88 |
| granite-3.3-8B | 0.28 | 0.82 | 0.24 | 0.75 | 0.91 |
| SmolLM3-3B | 0.24 | 0.68 | -0.13 | 0.55 | 0.85 |
| Llama-3.1-8B | 0.14 | 0.46 | 0.51 | 0.63 | 0.71 |
| Olmo-3.1-32B | -0.11 | 0.44 | -0.02 | 0.56 | 0.67 |
| Gemma-2-9B | -0.20 | 0.69 | 0.27 | 0.81 | 0.89 |

- Random keys reach 0.44-0.86, because the horizon is the main thing that varies across these prompts, so a random
  readout often correlates with it by chance. The bar is high, and the ceiling shows it can be cleared.
- Run 2 failed Qwen3-1.7B (re-extracted here; its pass is narrow, 0.76 against 0.71).

## B: steering from Qwen3-8B

| Recipient, key            | B1 swap: share of self-swap   | p vs random key | p vs shuffled key | B2-B4 (6 tests each)     |
| ------------------------- | ----------------------------- | --------------- | ----------------- | ------------------------ |
| Gemma 4 31B, text (run 2) | 53%                           | < 1e-20         | < 1e-20           | 0 pass                   |
| **Gemma 4 31B, chat**     | **85%** (+7.5 of +8.8 logits) | 4e-4            | 2e-9              | 0 pass                   |
| Olmo-3.1-32B, text        | 46% (+0.09 of +0.20)          | 0.07            | 2e-8              | 0 pass                   |
| Olmo-3.1-32B, chat        | none (self-swap +0.001)       | 0.98            | 0.65              | 1 nominal (B4, layer 35) |

- Key choices: Gemma B1 chat key, all positions, ridge 0.01, depth 0.2; Olmo B1 chat key, word ends, ridge 0.001,
  depth 0.4; Olmo text key, fact-swap test chose text anchors at 0.35.
- The mapped direction's cosine with the recipient's own: Gemma -0.03 / -0.11 (layers 33 / 38), Olmo +0.01.

## Caveats (run 3)

- **Downloads:** Hugging Face's CDN fell to 0.03-1 MB/s on both Czech hosts. Weights came from the same repos on
  ModelScope, each file's sha256 checked against Hugging Face's (`plato/fetch.py`).
- **Apertus overflow:** 11 of 8,000 fact rows and 31 of 6,228 text rows held values past float16's range; key fits
  now drop non-finite rows (tested). No other model had any.
- **A1 near-ties:** the box and the laptop differ by ≤ 0.01 in A1 R², which moves the best depth for Mistral
  (0.5 vs 0.7) and Olmo-32B (0.25 vs 0.3), and so their A2 numbers; every A2 pair passes either way.
- **Spend:** `just burn` went from $102.14 to $112.19, $10.05 against the $10 budget and $1.19 past §9's $111 stop.
  The two boxes account for about $6.2 (plato3 about $1.5 before its downloads stalled; plato4 about 4.2 h at
  $1.12/h); the rest could not be attributed.

---

# Run 2 (2026-12-03)

**Data**
- `SPAR/results/plato/plato/`: the run 2 rerun. Its `Qwen3-1.7B` and `gemma-2-9b-it` are symlinks to run 1, which was
  valid for those models.
- `SPAR/results/plato_run1/`: run 1. Gemma 4 anchors are invalid there (see Caveats).
- Analysis: `analysis.json` and `../analysis_log.txt`, from `python -m plato.analyze <root> --a3-nulls 100`.

**Setup**
- Thinking off.
- The answer slot is prefilled with "I choose:". The readout is the far-minus-near label log-odds; no generation.
- **Key:** a closed-form rotation plus one scale (Hazy Research's Plato's Key; no code or keys were released, so it
  was refit here).
  - It is fit on generic anchors only: wikitext word ends, chosen over CounterFact subjects by the post's fact-swap
    test.
  - No horizon data from the target model enters the key.

## Answers

1. **Raw RSA between the 7 models' horizon geometries is high.** *Superseded by §10.1 / run 4 A2:* this free-
   permutation null is passed by any two models that both read out log h; the partial test finds no shared
   structure beyond log h and unit words, except in pairs with granite. (This line first read "the horizon
   manifold holds across all 7 models".)
   - The 7 models:
     - Qwen3 1.7B, 4B, 8B and 14B;
     - Qwen3.5-2B;
     - Gemma-2-9B;
     - Gemma 4 31B.
   - Measure: Spearman correlation of the 48 x 48 distance matrices of per-horizon mean states, with no fitting
     across models.
   - Result: all 21 pairs give rho = 0.50-0.86, against 99th-percentile nulls of 0.12-0.17.
   - Qwen3-8B vs Gemma 4: 0.85.
2. **Zero-shot readout through the key works within Qwen3, not across families.**
   - The pre-registered A3 rule passes for Qwen3-4B and Qwen3-14B. It fails for Qwen3-1.7B, Qwen3.5-2B, Gemma-2 and
     Gemma 4.
   - A horizon-fit rotation decodes 0.82-0.97 for every model. So a rotation between the manifolds exists, but
     generic anchors don't find it across families.
3. **Steering Gemma 4 zero-shot with Qwen3-8B states:**
   - A Plato-style swap at the horizon token works (pre-registered B1 passes).
   - Adding the rotated Qwen direction fails on all three prompt types: no stated horizon, implicit horizons, and
     stated horizons. Gemma's own direction steers strongly at layer 38.

## A1: within-model probe (whole horizons held out)

Every model reads log10 horizon linearly at pre-label: held-out R² 0.98-0.99. At the horizon token itself it is
1.00.

The same probe on implied-horizon rows (e.g. "until my daughter starts college") gives these Spearman correlations:

| Model | Implied-horizon rho |
|---|---|
| Qwen3-1.7B | 0.54 |
| Qwen3-4B | 0.78 |
| Qwen3.5-2B | 0.79 |
| Qwen3-8B | 0.83 |
| Gemma 4 31B | 0.83 |
| Gemma-2-9B | 0.90 |
| Qwen3-14B | 0.91 |

## A2: manifold shape across models (RSA, each model at its best pre-label depth)

|  | Q3-4B | Q3-8B | Q3-14B | Q3.5-2B | Gemma-2 | Gemma 4 |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.60 | 0.75 | 0.71 | 0.52 | 0.57 | 0.86 |
| Qwen3-4B | | 0.79 | 0.85 | 0.70 | 0.84 | 0.67 |
| Qwen3-8B | | | 0.84 | 0.61 | 0.84 | 0.85 |
| Qwen3-14B | | | | 0.68 | 0.84 | 0.79 |
| Qwen3.5-2B | | | | | 0.63 | 0.50 |
| Gemma-2-9B | | | | | | 0.64 |

Permutation nulls (1,000 shuffles of the horizon labels): 99th percentile 0.12-0.17 for every pair, p = 0.001.

## A3: zero-shot decoding into Qwen3-8B

Each model's pre-label states are mapped into Qwen3-8B at depth 0.55 by the text-anchor key, then read by Qwen3-8B's
own probe. Each cell is a Spearman correlation with the true log-horizon.

| Model -> Qwen3-8B | Zero-shot | Max of 100 random keys | Pass (p < 0.01) | Horizon-fit ceiling (held-out half) |
|---|---|---|---|---|
| Qwen3-14B | 0.94 | 0.80 | yes | 0.97 |
| Qwen3-4B | 0.89 | 0.70 | yes | 0.94 |
| Qwen3.5-2B | 0.77 | 0.84 | no | 0.82 |
| Qwen3-1.7B | 0.76 | 0.78 | no | 0.95 |
| Gemma 4 31B | 0.47 | 0.73 | no | 0.89 |
| Gemma-2-9B | -0.20 | 0.71 | no | 0.89 |

The random-key null is strong (0.70-0.84): horizon is a large variance direction at pre-label, so even a random
readout correlates with it.

The decoded values are badly offset (MAE 2.8-7.9 decades). The key's means come from raw-text anchors, not from
chat prompts; only the ordering transfers.

## B: steering Gemma 4 31B with Qwen3-8B states, zero-shot

**Fact swap, choosing the key (the post's own test)**
- Gemma's self-swap recall: 25-36%.
- The mapped Qwen key reaches at most 9%, at depth 0.4 (Qwen L14 -> Gemma L24, text anchors).
- Random and shuffled keys: 1%.
- The key carries real information, at about 25% of self-swap; the post reports 73% on base models.

**B1: stated horizon, swap at the horizon token (Gemma L24; 236 items)**

The donor is the same item rendered with "100 years" (if its own horizon is short) or "1 day" (if long).

| Arm | Signed shift toward donor (logits) | Long donor / short donor | Answer on the donor's side |
|---|---|---|---|
| Unedited | 0 | | 63% |
| **Mapped Qwen key state** | **+7.0** | +10.0 / -4.3 | **76%** |
| Mapped Qwen difference (Gemma's own key state + rotated donor-minus-own) | +6.2 | +10.5 / -2.3 | 72% |
| Random key | -1.0 | +1.0 / +2.8 | 59% |
| Shuffled-pair key | +0.4 | +3.1 / +2.1 | 62% |
| Gemma self-swap (ceiling) | +13.1 | +17.0 / -9.7 | 93% |

- The mapped arm against each control: paired sign test p < 1e-20 (it underflows to 0). It reaches 53% of self-swap.
- The controls move both donor groups the same way, so their shifts are generic disruption.
- Only the mapped states push the answer in the donor's direction.
- The difference arm was added after run 1 and is exploratory. It keeps Gemma's own key state, so the mapped arm's
  effect is not an artefact of replacing the state.
- For scale: Gemma's own long-minus-short contrast is 3.25 logits, and the full donor prompt moves it by 11.0.

**B2-B4: add the rotated Qwen long-minus-short direction at the template-suffix tokens**

- Doses ±1 and ±4.
- Compared against 20 random directions of the same norm.

| Set | Layer | Slope: mapped | Slope: Gemma's own | Null range | p (mapped) | Gemma's own at dose +4, fraction of contrast |
|---|---|---|---|---|---|---|
| B2 no horizon | 33 | -0.17 | +0.26 | -0.32..+0.26 | 0.90 | 0.08 |
| B2 no horizon | 38 | -0.07 | **+0.94** | -0.13..+0.08 | 0.86 | **1.17** |
| B3 implicit | 33 | -0.05 | +0.12 | -0.21..+0.10 | 0.62 | 0.24 |
| B3 implicit | 38 | -0.04 | **+0.49** | -0.27..+0.27 | 0.67 | **0.87** |
| B4 stated | 33 | -0.16 | +0.05 | -0.37..+0.28 | 0.71 | 0.38 |
| B4 stated | 38 | -0.05 | **+0.45** | -0.15..+0.15 | 0.62 | **1.46** |

- The mapped direction is orthogonal to Gemma's own: cosine 0.02 at L33, -0.001 at L38.
- At dose 4 it is larger than Gemma's own direction at dose 1 (L38), and still does nothing. So the failure is
  direction, not magnitude.
- Gemma's own direction steers all three prompt types at L38, including prompts with no stated horizon.

## Reading

- **log h is readable in every family; a shared shape beyond that is not shown, and the coordinates are not shared.**
  - Every model tested reads out log h linearly, and raw RSA between models is high; beyond log h and unit words,
    shared geometry is not shown (§10.1 partial test; only granite pairs pass).
  - A rotation fit on generic text recovers its coordinates within the Qwen3 family only.
- **The Plato-style state swap does transfer horizon information into Gemma 4.**
  - Mapped states move the answer in the donor's direction.
  - This was shown only on stated horizons, where there is a token to swap.
- **A rotated mean-difference direction does not transfer.**
  - The rotation keeps token-level key states usable, but it does not align the small difference direction that
    carries the horizon.
- **What a future test would be:** steering prompts with no stated horizon or an implicit one, zero-shot.
  - Implicit prompts: a swap at the implying phrase's last token.
  - No-horizon prompts: a key fit on chat-formatted anchors.
  - Not run here.

## Caveats

- **Precision and repeats:** bf16 throughout, one seed. The bf16 readout noise is ~0.3 logit per item, so effects are
  means over 157-288 items.
- **Run 1 bug:** Gemma 4's tokenizer adds no `<bos>` to raw text. Run 1 lacked it, so its Gemma 4 anchors and every
  mapped arm are invalid. Fixed in `inputs.raw_text_ids`; tested.
- **The key fit:** on wikitext word ends (6,228 pairs). CounterFact facts lost the fact-swap selection, and instruct
  models recall raw-text facts poorly (Gemma 4: 24% in its top 5).
- **Skipped models:**
  - Llama-3.1-8B is gated for the box token.
  - Qwen3.5-4B ran out of GPU memory, in the slow reference linear-attention path at 12k-token batches.
- **Cost:** two A100 80 GB runs, ~2.7 h, ~$3.4 (budget $5-6).
