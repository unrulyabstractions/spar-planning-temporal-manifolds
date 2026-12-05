# Plato's Key: does the horizon manifold transfer across models, and can a rotated Qwen state steer Gemma? (spec, 2026-12-02)

Status: approved 2026-12-03; run 2026-12-03, results in `PlatoKeyResults.md`. Budget: **$5-6 hard cap** (Jared, 2026-12-03, after a brief $4; first $5-9; starting
`just burn` reading: $85.53). §7b supersedes §7 and the model list in §2.

## 9. Run 3: new families and a chat-anchor key (2026-12-04, before any run-3 result)

Jared, 2026-12-04: "rent a box budget 10$ and try to get results cross model, if you need to generate a better
quality key this would be good too." Starting `just burn`: $102.14; stop by $111.

- **Why a new key:** run 2's key was fit on raw-text word ends. Every horizon readout (A3) and edit (B1-B4) happens
  inside the chat template, mostly at the answer slot, and the mapped Qwen direction came out orthogonal to Gemma's own.
- **Chat anchors** (`inputs.chat_anchor_rows`, 2,600 prompts, seed 0):
  - 1,500 CounterFact facts as a two-option completion quiz and 1,100 wikitext passages with a two-option
    description question, in the horizon prompts' layout and "I choose:" answer format.
  - Facts or passages with time or planning words (`inputs.TIME_WORDS`) are dropped, so the key still sees no
    horizon content.
  - Positions: 4 word ends inside the fact or passage, the first template-suffix token, the last token.
  - Split: 80% train, 20% held out by a hash of the prompt id.
- **Candidate keys** at one depth (`plato/keys.py`), fit on train prompts:
  - positions: all, suffix (tail and last), or words;
  - map: rotation (Plato's Key) or linear (ridge at 4 penalties).
- **Choice rule (pre-registered, no horizon data):** the highest top-1 retrieval of held-out chat prompts.
  - Each held-out source state, once mapped, must be nearest (cosine) to its own prompt's recipient state among
    all held-out prompts.
  - Scored at the last token for A3 and the B2-B4 directions, and at word ends for B1, whose depth is chosen the same
    way among 0.2-0.5.
- **Tests and pass rules:** unchanged from §5, rerun with the chat key.
  - A3 at the reference's best pre-label depth, against 100 random keys of the same gain.
  - B1-B4 on Gemma 4 31B.
  - Run 2's text-key results stay the comparison.
- **Second steering target:** Olmo-3.1-32B-Instruct (AI2), from Qwen3-8B, with both keys.
- **New families, Phase A only:**
  - Llama-3.1-8B-Instruct (Meta's repo; if the box token is refused, the unsloth mirror of the same weights under
    the Llama 3.1 license);
  - Olmo-3-7B-Instruct, phi-4, Mistral-7B-Instruct-v0.3, granite-3.3-8b-instruct;
  - then SmolLM3-3B, Apertus-8B and Falcon3-10B if time allows.
  - Run 2's models are re-extracted so `results/plato2/` stands alone.
- **The linear key is not Plato's Key.** It is a general linear map, still fit on generic anchors only. Results say
  which map the rule picked.
- **Box:** one A100 80 GB at about $1.12-1.26/h.
  - Driver: `plato/box_driver2.sh`, under the self-stop wrapper.
  - GPU deadline 5.75 h, hard stop 6.25 h: at most about $8.
  - Planned about 4.2 h, about $5.

## 7b. Rescope for the $4 cap (2026-12-03)

- **Box (A100 80 GB, $1.255/hr):**
  - Gemma 4 31B: anchors, the S/N/I states, fact-swap layer choice, and B1-B4.
  - Qwen3-8B: anchors, plus the S states at the horizon token. Pre-label states come from the saved E0
    think-off run.
  - Llama-3.1-8B-Instruct and Gemma-2-9B-it: anchors and S/N/I states, Phase A only.
  - Plan ~1.7 h ≈ $2.15. The box self-stops at 2.5 h ≈ $3.15.
- **Jared's xpu, $0:** Qwen3-1.7B, Qwen3-4B, Qwen3.5-2B and Qwen3.5-4B, through the same extraction
  code, for Phase A.
- **Dropped:** Qwen3.5-27B, Gemma-3-12B and Mistral (about 100 GB of downloads); Qwen3-14B (curve
  already saved, §1b).
- **Phase B cost:** the prompt prefix up to the first edited token is run once, and its KV cache is
  repeated across arms; only the tail is rerun with the edit. A built-in check requires a zero-edit tail
  to reproduce the full-forward log-odds within 0.05; otherwise the code falls back to full forwards
  with 10 nulls instead of 20.
- **All code is tested locally before renting.**
- **Update after the $5-6 cap (2026-12-03):** the small models move onto the box, since Jared is away and each
  takes ~2 min there. The extras, in order and each deleted after use: Llama-3.1-8B, Gemma-2-9B, Qwen3-1.7B,
  Qwen3-4B, Qwen3.5-2B, Qwen3.5-4B, Qwen3-14B. Plan ~1.5 h; hard stop 3.5 h (≤ $4.5).

## 1. Source method and what is new here

Plato's Key (Hazy Research blog, Cheng, Liu, Yau, Ré, 2026-11-25; no paper, code or keys released) maps
one LLM's hidden state into another's with a closed-form rotation and one global scale:

    z_B = mu_B + s R (z_A - mu_A),   R = U V^T from SVD(Z~_B Z~_A^T),   s = ||Z~_A||_F / ||Z~_B||_F  (as written in the post; checked against the data, see §6)

It is fit on < 5k paired "keys" (hidden state at the last subject token of facts both models recall), at
one donor and one recipient layer (best at 22-38% of the recipient's depth), and is used by *replacing*
the recipient's state at that token. The post reports 41% median fact transfer (55% self-swap) on 12
base models (Qwen2.5, Gemma-2, Llama ...). It does not test Qwen3, Gemma 4, instruct models, or steering.

New here: (a) the horizon manifold compared across Qwen3 1.7/4/8/14B and Gemma 4 31B; (b) a Qwen3-8B to
Gemma 4 31B rotation fit **only on generic anchors**, with no horizon data from Gemma, used to steer Gemma.

## 1b. Free pre-check on saved activations (done 2026-12-02, CPU)

Qwen3-8B think-off raw pre-label states (E0 full bank, 471 prompts with a horizon) vs the Qwen3-14B
think-off curve saved in `steering_inputs/inputs_Qwen3-14B_answer_slot_off.npz` (48 per-horizon means,
top-8 PCs, L27/30/33; same seed-0 bank). Script: `/tmp/claude-1000/s/957680968625/scratchpad/recheck_8b_14b.py`.

- RSA (Spearman of the 48x48 distances), at matched depth (8B L24-27 vs 14B L27-33): rho 0.48-0.51.
  Permutation null 99th percentile: 0.15-0.19, p < 0.001. Early 8B layers (L6-18): 0.19-0.32.
- Rotation fit on the curve itself (not zero-shot): fit on 24 horizons; the other 24 decode by nearest
  8B curve point to MAE 0.51-0.72 decades. Random rotations: 2.5-2.8 decades. The bank spans 8.7 decades.
- Limits: within one family, a horizon-fit rotation only (the A3 ceiling, not the generic-anchor key),
  and no Gemma (no horizon states saved). No anchor states exist for any model, so the zero-shot key
  needs new forward passes.

## 2. Decisions (Jared, 2026-12-02)

- Rotation fit on generic anchors only; a horizon-fit rotation is reported as an upper bound, labelled
  not zero-shot.
- Manifold check: Qwen3 1.7B, 4B, 8B, 14B and Gemma 4 31B. Steering target: Gemma 4 31B; source Qwen3-8B.
- Added 2026-12-03 ("check it against different models"): Phase A only (A1-A3; rotation into Qwen3-8B
  fit on generic anchors) for Qwen3.5-4B, Qwen3.5-27B, Gemma-2-9B-it, Gemma-3-12B-it,
  Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3. Not steered. A gated model the box token can't
  download is skipped and reported.
- Spec approved by Jared 2026-12-03.
- Thinking off. Readout: far-minus-near label log-odds at the label position after the "I choose:"
  prefill (`model_io`), no generation.
- Steering form by prompt type: stated horizons get a Plato-style swap (and the add method, for
  comparison); no-horizon and implicit prompts get the rotated direction added, dose-swept, against nulls.

## 3. Data

| Set | Source | n | Kept positions |
|---|---|---|---|
| Stated (S) | Alan's full bank (`full_bank.py`), 48 horizons, 30 s to 500 y | ~480 | last horizon token, end of user turn, pre-label |
| No horizon (N) | same generator, horizon line removed | ~160 | end of user turn, pre-label |
| Implicit (I) | `implied_bank.py` families A-C (implied rows, explicit twins, null twins) | 288 | last token of the implying phrase, end of user turn, pre-label |
| Anchors, facts | CounterFact subjects (ROME), last subject token; kept if both models rank the true answer's first token in their top 5 | up to 5k | last subject token |
| Anchors, text | wikitext, tokens ending at the same character offset in both tokenizers | 5k | that token |

All layers are kept at these positions (Gemma: 60 layers x 5376 dims; about 2 GB fp16 in total).

## 4. Phase A: does the manifold hold across models? (box: extraction; CPU: analysis)

- **A1 within model:** a ridge probe for log10 horizon at each layer, cross-validated holding out whole
  horizons (memory: probe CV leaks). R² against relative depth, one curve per model.
- **A2 geometry, no cross-model fitting:** per-horizon centroids (48) at each model's best layer; RSA
  (Spearman of the centroid distance matrices) for every model pair; null: permuted horizon labels
  (1,000). 3D PCA plot per model.
- **A3 zero-shot decoding:** the Qwen3-8B probe is applied to Gemma states mapped into Qwen space by
  the generic-anchor rotation. Reported as Spearman ρ and MAE in decades. Null: random rotations.
  Ceiling: a rotation fit on horizon states from half the horizons, scored on the other half.

**Choosing the rotation without horizon data:** rotations are fit at matched relative depths
{0.25, 0.33, 0.45, 0.55, 0.65}. The post's fact-swap test on held-out facts picks the anchor set and
the key layer pair: replace Gemma's subject key with the rotated Qwen key and score Gemma's answer.
This replicates the post on new models and checks that the rotation works at all before any horizon test.

## 5. Phase B: zero-shot steering of Gemma 4 31B (box)

The source vector comes from Qwen3-8B only:
- **Direction:** d_q = mean(long-horizon states) - mean(short-horizon states) at pre-label, think off.
- **Source layer:** Qwen3-8B's best steering layer, chosen on Qwen3-8B itself.
- **Gemma layer:** matched by relative depth, using the generic-anchor rotation fit at that pair.

**Unit of effect:** fraction of Gemma's own regime contrast (its mean log-odds gap between long and
short stated horizons). Doses α ∈ {±0.5, ±1, ±2, ±4}, in units of Gemma's mean residual norm at that
layer x |s R d_q| / |mean state|. The exact scaling is fixed in code before the run.

- **B1, stated, swap:** at Gemma's last horizon token and the key layer pair, replace the state with
  the rotated Qwen3-8B state of the same item with the horizon on the other side (e.g. 1 week <-> 20
  years). Outcome: shift toward the donor's regime.
  - Ceiling: Gemma self-swap (its own state from the donor prompt).
  - Nulls (the post's controls): random rotation; rotation fit on shuffled anchor pairs.
- **B2, no horizon, add:** add α·R d_q at pre-label and the turn-end tokens.
  - Nulls: 20 random Gemma directions of equal norm, plus R_random d_q.
  - Ceiling: Gemma's own CAA direction (uses Gemma horizon data; labelled).
- **B3, implicit, add:** as B2, on the implied rows. Also checks that Gemma's unsteered log-odds track
  the implied horizon.
- **B4, stated, add:** as B2, on stated prompts: can the transferred direction override a stated horizon?

**Pre-registered pass rules:**
- The manifold holds if RSA > the 99th percentile of the null for every Qwen<->Gemma pair.
- A3 holds if zero-shot decoding beats every random rotation, with p < 0.01 over 100 rotations.
- Steering transfers, per set (B2-B4), if the dose-response slope of the transferred direction is
  above all 20 null slopes (p <= 1/21) with the predicted sign. Magnitude is reported as a fraction of
  the regime contrast and of the Gemma-CAA ceiling.
- B1 transfers if the swap shift beats both controls (paired sign test, p < 0.01).

## 6. Risks I expect

- The post validates only token swaps on base models. Adding a rotated *direction* to an instruct model
  is an extrapolation and may fail even if A3 passes. A3 and B1 separate "the rotation maps the
  manifold" from "a direction steers".
- bf16 readout noise is ~0.3 logit per item (memory). The 31B does not fit in fp32 on 80 GB, so
  effects are means over 150-480 paired items, never single items.
- The post's scale `s = ||Z~_A|| / ||Z~_B||` maps A to B, so it looks inverted. I fit `s` both ways and
  keep the one that reproduces Gemma's norms on held-out anchors (the post says matching the
  recipient's scale matters).
- Gemma 4 thinking-off template and label tokens: checked with a tokenizer-only test before renting.

## 7. Box plan and cost

- **Box:** one A100 SXM4 80 GB, $1.255/hr (the only offer at search time, Montana); `just box=plato up 4h 79`.
- **Run order:**
  1. Download all five models in the background.
  2. Qwen extraction and anchors (small models first).
  3. Gemma extraction and fact-swap layer choice.
  4. Phase B.
  - Phase A analysis runs on CPU locally after `sync`.
- **Time:** about 3-3.5 h, about $4-4.5.
- **Hard stops, enforced on the box (memory: box hard deadline):**
  - every job runs under `timeout`;
  - a self-stop timer at 5 h, about $6.3;
  - `just box=plato down` as soon as Phase B is synced.
- **If the offer is gone:** another NA/Europe 80 GB card only if $/hr x 4 h stays under $6; otherwise ask.

## 8. Code (new, `jared/plato/`)

| File | Does | Tested how |
|---|---|---|
| `rotation.py` | closed-form fit and apply; random-rotation and shuffled-pair controls | pure numpy tests: recovers a planted rotation and scale, dims A != B |
| `anchors.py` | CounterFact facts, wikitext boundary-aligned tokens | tokenizer tests (Qwen3, Gemma 4 cached) |
| `prompts.py` | S, N and I sets with their kept positions, thinking off | tokenizer tests: positions land on the intended tokens for both models |
| `extract.py` | all-layer states at the kept positions, label log-odds, fact recall | box |
| `steer.py` | B1-B4 hooks (replace, add) via `steer.layers.decoder_layers` | tiny random Qwen3 test, as in `tests/` |
| `analyze.py` | A1-A3 and B summaries, figures | CPU, on synced results |

Results go to `PlatoKeyResults.md`, plus a published page if you want one.
