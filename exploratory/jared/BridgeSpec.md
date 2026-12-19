# Bridge: Qwen3-8B centroids, mapped by a Plato key, in the main run's centroid edit on Gemma 4 31B

Pre-registered 2026-12-06, before any code or output. Approved by Jared 2026-12-06 with a $6 GPU cap.
Code: `plato/bridge.py`, `plato/box_driver_bridge.sh`; tests: `tests/test_bridge.py`. Results go in
`BridgeResults.md`. Nothing in `steering/`, `main_experiment/` or `prompt_bank/` is modified: the bridge imports
Alan's `steering/steer_horizon.py` and `steering/steer/*` and Augusto's `main_experiment/report_card.py` as they are.

## 1. Question

Plato's Key showed a horizon state taken from Qwen3-8B, mapped into Gemma 4 31B by a key fit without horizon data,
moves Gemma's answer (B1 swap, layer 12, 85% of Gemma's own swap). The main run (`main_20261204`, experiment m1)
showed Gemma's own per-horizon centroids, written over the " years" token at layer 20, make the answer follow the
target horizon 90.5% of the time (no edit 51.8%, text rewrite 92.5%). Do **Qwen3-8B's** centroids, mapped by a
Plato key, do the same, scored by the main run's own metric?

## 2. Fixed choices (not tuned on any outcome)

- **Recipient:** google/gemma-4-31B-it, layer 20 (the main run's layer), site = last horizon token (" years"), as
  `steer_horizon.py` stage `centroids` does it.
- **Source:** Qwen/Qwen3-8B, layer 12 (depth 1/3 = 20/60 = 12/36).
- **Centroids:** both models' centroids come from `steer_horizon.py` unmodified, with the main run's bank flags:
  `--bank t0_eval_s1 --centroid-bank t0_s0 --centroid-split extraction --absolute` (25 targets, log10 years
  −0.2 … 2.2; each centroid is the mean state over the t0_s0 extraction prompts rewritten to that target).
- **Key:** Plato's chat-anchor key at depth 1/3 for both models (anchors re-extracted at exactly these two layers),
  chosen by `plato/keys.choose(src, rec, 1/3, "words")`, i.e. by horizon-free held-out retrieval only.
- **Mapping:** mapped centroid k = key(Qwen centroid k). No rescaling, no centring, no fitting on Gemma's centroids.

## 3. Arms (Gemma 4, one process, same items)

| arm | what is written at " years", layer 20 | role |
|---|---|---|
| `replace_q8` | mapped Qwen centroid of the target | **primary** |
| `moveto_q8` | add (mapped curve at target − mapped curve at the prompt's own horizon) | secondary (free of the key's offset) |
| `replace`, `moveto`, `own`, text rewrite, unedited | as in `stage_centroids` (rerun here) | reference |
| `shufmap<j>`, j = 0..18 | replace by mapped centroids with targets permuted (seed j) | null 1 |
| `shufkey<j>`, j = 0..18 | replace by Qwen centroids mapped through a key fit on shuffled anchor pairs | null 2 |

Context, reported but not part of the rule: Qwen3-8B's own `replace` follow share at layer 12 (from the Qwen run).

## 4. Units and metric

`main_experiment/report_card.py --layer 20 --subset all`: follows share over the high-return t0_eval_s1 prompts
(rstar ≥ 0.10) × 25 targets with |target − log10 far delay| ≥ 0.2, 95% intervals by pair bootstrap.

## 5. Pass rule

`replace_q8` **transfers** if both hold:
1. its follow share is above every one of the 19 `shufmap` draws **and** every one of the 19 `shufkey` draws
   (p = 1/20 = 0.05 per family, the floor with 19 draws);
2. the 95% interval of (`replace_q8` − unedited) is above 0.

Reported with it, whatever the outcome: the **transfer share** (`replace_q8` − unedited) / (`replace` − unedited)
with its bootstrap interval. A share ≥ 0.5 is called strong, 0.2–0.5 partial, below 0.2 weak. The same numbers for
`moveto_q8` are secondary. Expectation written now: partial (a precheck on run 3's layer 18/11 states kept the
horizon order, ρ = 0.97, but the mapped curve was 0.43× as steep as Gemma's and offset from it).

## 6. Validity checks (must hold, else the run is reported as broken, not as a result)

- Gemma's same-process `replace` reproduces the main run's 90.5% within its interval, and its recomputed layer-20
  centroids match `centroids_m1.npz` (HF dataset `CodeReclaimers/spar-steering-gemma-4-31b`) to bf16 noise.
- " years" is the last site token for every rewritten prompt in both tokenizers (preflight on the box).
- With the same model as source and recipient (CPU test, tiny model), the bridge's replace rows equal Alan's.

- **Thresholds fixed 2026-12-06, before launch** (set during implementation, before any output): "to bf16 noise"
  means the largest per-target relative error ‖ours − m1‖/‖m1‖ ≤ 0.02; "reproduces 90.5%" means 0.905 lies inside
  this run's 95% interval for `replace`. If the deadline leaves fewer null draws than planned (19, or 9 after the §7
  drop), the §5 verdict is reported as undecided, not as pass or fail.
- **Implementation notes:** Alan's stage runs with `--n-shuffles 0` (no `shuffleNN` shift arms; they don't touch the
  centroids or the reference arms). `pbank.local_model.model_revision` is patched at runtime to return None for a
  local model directory (it raises with huggingface_hub 1.31); it only changes a provenance field.

## 7. Box and budget

One A100 80 GB (NA/Europe), ~3.5 h estimated. Cap **$6** (spend before: $119.47 by `just burn`). GPU deadline
4.2 h after start and a hard self-stop 4.6 h after start, enforced on the box. Order: Qwen run and anchors, then
Gemma anchors, reference arms, primary and secondary arms, then nulls (rows flushed as written, resumable). If the
measured rate after 10 minutes of nulls projects past the deadline, the nulls drop to 9 per family (p floor 0.1;
the rule then reads "above every draw", reported with that floor). Nothing else changes after launch.

## 8. Reverse run, pre-registered 2026-12-06 before any output: Gemma 4's centroids into three other models

Approved by Jared 2026-12-06: recipients Qwen3-8B, phi-4, Mistral-7B-Instruct-v0.3; cap **$6**, separate from §7's
and launched after the forward run (it needs the Gemma layer-20 chat anchors the forward run saves).

- **Source centroids:** the main run's own, unmodified: `centroids_m1.npz`, key `L20` (HF dataset
  `CodeReclaimers/spar-steering-gemma-4-31b`, `steering/results/main_20261204/`). No Gemma GPU work in this run.
- **Source anchors:** Gemma 4's chat anchors at layer 20, saved by the forward run.
- **Recipient layer:** round(n_layers / 3), read from each model's config and logged (Qwen3-8B 12; phi-4 and
  Mistral as their configs give). Key: `keys.choose(gemma, recipient, 1/3, "words")`, horizon-free retrieval only.
- **Per recipient, same items, same metric (§4):** Alan's `stage_centroids` run unmodified on the recipient (its own
  `replace`, `moveto`, text rewrite, unedited), then `replace_g4` (primary), `moveto_g4` (secondary), and 19
  `shufmap` + 19 `shufkey` nulls, built exactly as in §3 with the roles swapped.
- **Inclusion (fixed now):** a recipient is scored only if its own `replace` beats its unedited share with the 95%
  interval of the difference above 0. Otherwise it is reported as "own edit does not steer; transfer not scored".
- **Pass rule per recipient:** §5 unchanged, with `replace_g4` in place of `replace_q8` and the recipient's own
  `replace` as the denominator of the transfer share. The headline is the count of included recipients that pass,
  out of those included; no family-wise claim is made beyond that count.
- **Validity:** " years" is the last site token in each recipient's tokenizer (preflight); the chat template renders
  the bank's prompts without error (Mistral has no system role: if the bank uses one, the recipient is reported as not
  run, not adapted).
- **Box:** one A100 80 GB, models in the order Qwen3-8B, phi-4, Mistral; GPU deadline and hard self-stop set from the
  $6 cap at the rented $/hr; a recipient that cannot finish before the deadline is skipped and reported as not run.
  If the measured rate projects past the deadline, nulls drop to 9 per family as in §7.
- **Decision 2026-12-06, before launch (Jared):** Mistral-7B-Instruct-v0.3 is not run. Its template and " years"
  token pass, but pbank's `LocalChatModel` only knows Qwen's and Gemma's end-of-turn tokens, so Alan's stage can't
  load it; per the rule above it is reported "not run, not adapted" (the driver still records its preflight). The
  reverse run's recipients are Qwen3-8B (layer 12) and phi-4 (layer 13). Box: GPU deadline start + 4.0 h, hard stop
  start + 4.4 h. `score --inclusion-rule` applies the inclusion rule above.
