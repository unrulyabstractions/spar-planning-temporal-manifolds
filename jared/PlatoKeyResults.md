# Plato's Key results: the horizon manifold across models, and zero-shot steering (runs 2-3, 2026-12-03 to 05)

Spec: `PlatoKeySpec.md` (run 3: §9). Code: `plato/` (tests: `tests/test_plato.py`). Shareable write-up: https://claude.ai/artifact/RZ7xD9S5KPPGGQAvcE9BLN (includes the next model families to test).

# Run 3 (2026-12-05): 7 more families, a chat-anchor key, a second steering target

**Data:** `SPAR/results/plato4/` (16 models, 3 steering folders). Analysis: `analysis.json` and
`analysis_log_local.txt`, from `python -m plato.analyze SPAR/results/plato4 --a3-nulls 100` on a laptop CPU.
The box's own analysis (`analysis_log.txt`) stopped at A3 on an Apertus float16 overflow (see Caveats).

## Answers

1. **The horizon manifold holds in every one of 16 models, from 8 developers.**
   - New families: Llama-3.1-8B, Olmo-3-7B, Olmo-3.1-32B, phi-4, Mistral-7B-v0.3, granite-3.3-8B, SmolLM3-3B,
     Apertus-8B, Falcon3-10B. Re-extracted: Qwen3 1.7/4/8/14B, Qwen3.5-2B, Gemma-2-9B, Gemma 4 31B.
   - A1: a probe reads log10 horizon at pre-label with held-out R² 0.97-0.99 in every model; on implied-horizon
     rows it gives rho 0.54-0.91.
   - A2: all 120 model pairs have the same geometry, rho 0.32-0.91 (median 0.67), every one above its
     99th-percentile null (at most 0.22), p ≤ 0.001.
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

| Recipient, key | B1 swap: share of self-swap | p vs random key | p vs shuffled key | B2-B4 (6 tests each) |
|---|---|---|---|---|
| Gemma 4 31B, text (run 2) | 53% | < 1e-20 | < 1e-20 | 0 pass |
| **Gemma 4 31B, chat** | **85%** (+7.5 of +8.8 logits) | 4e-4 | 2e-9 | 0 pass |
| Olmo-3.1-32B, text | 46% (+0.09 of +0.20) | 0.07 | 2e-8 | 0 pass |
| Olmo-3.1-32B, chat | none (self-swap +0.001) | 0.98 | 0.65 | 1 nominal (B4, layer 35) |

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

1. **The horizon manifold holds across all 7 models.**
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

- **The shape is shared across families; the coordinates are not.**
  - The horizon manifold has the same geometry in every model tested.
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
