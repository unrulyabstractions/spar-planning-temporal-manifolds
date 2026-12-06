# Plato's Key: a reviewer's entry point (2026-12-06)

One page to review the Plato's Key work without reading the whole history. Paths are relative to `jared/` unless
they start with `~/SPAR/`. Run all python from `jared/` with `~/miniconda3/envs/mp/bin/python` (CPU is enough for
every analysis; no model is loaded).

## The question

The main run (Gemma 4 31B, Alan's pipeline, `main_experiment/`) shows a model holds a stated time horizon ("over the
next 5 years") on a curve of hidden states, and that writing a target horizon's centroid over the " years" token
steers the near/far choice like rewriting the prompt. Plato's Key asks whether that horizon structure is **shared
across models**: (A) is the geometry the same, and can one model's states be read through another's probe; (B) can a
horizon state taken from one model (Qwen3-8B), mapped by a linear "key" fit **without any horizon data**, steer a
different model. The key idea and name come from Hazy Research's "Plato's Key" post; no code was released, so it was
re-implemented here.

## Tests (letters used in every doc)

- **A1** within-model probe: log10 horizon from the state, whole horizons held out.
- **A2** RSA: Spearman ρ between two models' 48×48 distance matrices of per-horizon mean states. Three nulls:
  horizon-label shuffle; shuffle within unit word (years/months/...); and the **partial** test, which removes log h
  and the unit word from both matrices first (the honest test of "shared beyond the obvious variable").
- **A3** zero-shot decoding: map a model's states into Qwen3-8B with the key, read with Qwen3-8B's probe; pass if
  ρ beats every one of 100 random keys.
- **B1** state swap: at the horizon token, replace the recipient's state with the mapped Qwen3-8B state of another
  item (the donor); score the donor-signed shift of the far-minus-near log-odds, as a share of the recipient's own
  swap (its own state of the donor item). **B2-B4**: add a mapped horizon direction instead of swapping.

## Runs and where their data is (folder names are one ahead of run numbers)

| run | date | data | what it did | spec |
|---|---|---|---|---|
| 1 | 12-03 | `~/SPAR/results/plato_run1/` | first pass; Gemma 4 anchors invalid (no `<bos>`) | §1-8 |
| 2 | 12-03 | `~/SPAR/results/plato/plato/` | 7 models, text key, A1-A3, B on Gemma 4 | §1-8, 7b |
| 3 | 12-05 | `~/SPAR/results/plato4/` | 16 models / 8 developers, chat key, B on Gemma 4 and Olmo-32B | §9 |
| 4 | 12-06 | `~/SPAR/results/plato5/plato5/` | B1 into phi-4, gemma-2, Mistral, granite, Qwen3-14B | §10 |
| 5 | 12-06 | `~/SPAR/results/plato6/plato6/` | B1 ranked among 200 random + 200 shuffled keys, 10 units | §11 |

Spec: `PlatoKeySpec.md` (each run's rules were written before its output; §10 and §11 are dated). Results:
`PlatoKeyResults.md`, newest run first. Each run folder has `analysis.json` and `analysis_log*.txt`.

## What the evidence supports (and how it was tested)

| claim | status | evidence |
|---|---|---|
| Every model encodes log horizon linearly | pre-registered, strong | A1 R² 0.97-0.99 in all 16 models (run 3) |
| Geometry is shared beyond log h and unit words | **not supported** | run 3 A2: label-shuffle 120/120 pairs, within-unit 119/120, **partial 7/120, all with granite**; run 4: 3/15, all granite. Low power (§10.1) |
| Zero-shot readout through a generic key | within Qwen3 only | A3 passes Qwen3-1.7B/4B/14B with the text key; fails all other families; the chat key fails everywhere (it squashes the horizon direction) |
| Qwen3-8B state swap steers other models (B1) | pre-registered; holds in 4 models from 3 other developers + Qwen3-14B | run 5: beats all 400 null keys in 9/10 units (p = 0.005 floor); moves the answer by horizon (p < 0.01) with 38-85% of own swap in Qwen3-14B text, gemma-2 chat, phi-4 text/chat, Mistral text; Gemma 4 85% (horizon sign test p 0.10, explained below) |
| Mapped swap reproduces the recipient's own swap item by item | exploratory | per-item r 0.98 (Gemma 4) vs ≤ 0.82 for any null key; thin margins for phi-4 text and gemma-2 chat |
| Adding a mapped direction steers (B2-B4) | **fails** | 1/18 nominal passes in run 3, chance level; not repeated |
| granite (IBM) and Olmo (AI2) take the swap | no | granite chat fails; granite text "passes" with a 0.02-logit shift; Olmo p = 0.07 |

## Known weak points a reviewer should press on

1. **Rank tests can pass without transfer.** In Qwen3-14B and granite the null keys push the answer *away* from the
   donor on average, so a key that does nothing outranks them (granite text). Read rank p together with the shift
   size and the horizon sign test.
2. **Items are not independent:** 236 items share 48 horizons. Use horizon-clustered tests (`PlatoKeyResults.md`,
   "Recheck by horizon"). Item-level p values in early runs overstate significance.
3. **Gemma 4's own swap goes the donor's way in only 32/48 horizons**, so its horizon sign test cannot show transfer;
   the per-item correlation is the better measure there, but it is exploratory and null keys already correlate
   0.15-0.8 with the own swap (item susceptibility).
4. **Run 3 headline sentences over-claim** ("all 120 model pairs have the same geometry", "shape is shared across
   families"): the partial test does not support them. Not yet rewritten in the run 3 section.
5. **Key choice:** text key vs chat key is chosen per recipient by a horizon-free rule, but neither is consistently
   better; reporting the better key per model is a mild forking path (both are in the tables).
6. **Coherence:** every model orders the regimes correctly (both > none > near), Mistral weakly; the probability
   mass on the two answer labels was never checked (would need a GPU rerun).
7. **bf16 noise** in batched readouts is 0.1-0.4 logit per item; small shifts (granite, gemma-2 text) are within it.
8. **Different site from the main run:** Plato's Gemma 4 swap is at layer 12 with one donor item's state; the main
   run writes a per-horizon centroid at layer 20. `BridgeSpec.md` (pre-registered, not yet run) tests the main run's
   own edit with mapped centroids in both directions.

## Code map (`plato/`)

| file | role |
|---|---|
| `inputs.py` | prompt sets (S stated, N no-horizon, I implied, SD donor pairs, facts/text/chat anchors); Gemma `<bos>` for raw text |
| `extract.py` | forward passes, saves per-set states at the depth grid (`<model>/<set>.npz`) |
| `keys.py`, `rotation.py` | key candidates (ridge linear, rotation + scale), `choose` by held-out horizon-free retrieval |
| `probe.py` | A1 probe, whole horizons held out |
| `steer.py` | B1-B4 on a recipient: text key by fact swap, chat key by retrieval; `run_arms` on a cached prefix; `--null-keys` (run 5) |
| `analyze.py` | A1-A3 and B scoring; `b1_key_null` (run 5 rank test) |
| `fetch.py` | ModelScope-first downloads, sha256-checked |
| `box_driver*.sh` | one driver per run (2, 4, 5); wrapped by `autoresearch/box_genpatch_job.sh` (timeout + self-stop) |
| `bridge.py` | bridge to the main run (in progress) |

Tests: `tests/test_plato.py` (`pytest -q tests/test_plato.py`).

## Reproduce the tables from saved data

```
python -m plato.analyze ~/SPAR/results/plato4 --a3-nulls 100      # run 3: A1, A2 (all three nulls), A3, B
python -m plato.analyze ~/SPAR/results/plato5/plato5 --skip-a3   # run 4: B1 (§10)
python -m plato.analyze ~/SPAR/results/plato6/plato6 --skip-a3   # run 5: B1 + B1_key_null (§11)
```

The run 5 exploratory correlation table and the horizon-clustered recheck were computed ad hoc from each unit's
`steer_*/B1.npz` and `B1_null.npz` (arms: mapped, random_key, shuffled_key, self_swap, mapped_delta; effects ×
donor_sign = donor-signed shift); the formulas are stated under each table in `PlatoKeyResults.md`.
