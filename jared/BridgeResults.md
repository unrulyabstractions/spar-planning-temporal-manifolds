# Bridge results: Qwen3-8B centroids, mapped by a Plato key, in the main run's centroid edit on Gemma 4 31B

Spec: `BridgeSpec.md` (pre-registered 2026-12-06, before any output). Code: `plato/bridge.py`,
`plato/box_driver_bridge.sh`; tests `tests/test_bridge.py`.

## Forward run (2026-12-06), §1-7

**Data:** `~/SPAR/results/bridge/bridge/` (`qwen/`, `gemma/`, `bridge_result.json`, `log.txt`). Box `bridge`, A100
80 GB at $1.015/h, 17:02-19:52 UTC, every step exit 0; copied off the stopped disk. Cost $4.09 of the $6 cap
(`just burn` $119.53 → $123.62).

**Validity (§6): all hold.**
- Gemma's own `replace`, rerun in this process: 90.5% [86.8, 93.6], the main run's 90.5% exactly.
- Recomputed Gemma layer-20 centroids vs the main run's `centroids_m1.npz`: max relative error 0.0002 (threshold 0.02).
- " years" is the last edited token for every rewrite in both tokenizers (0 failures).

**Key:** chat anchors, all positions, ridge linear map (λ = 0.01), held-out retrieval 0.86; chosen by the
horizon-free rule only. Qwen3-8B layer 12 → Gemma 4 layer 20.

**Nulls:** the §7 rate check measured 600 s per null pair after 10 minutes, so 19 pairs would have passed the
deadline; K dropped to 9 per family as pre-registered (p floor 0.1). The run finished 1.5 h before the deadline, so
the drop was needed for 19 but not for 9.

| arm | follows target | minus unedited | transfer share | null max (shuffled map / shuffled key) | §5 |
|---|---:|---:|---:|---:|---|
| **`replace_q8`** (primary) | **72.6%** [66.6, 78.3] | +20.6 [+14.3, +27.0] | **0.53** [0.40, 0.66] | 58.3% / 53.8% | **pass** (p = 0.1 each, the floor at K = 9) |
| `moveto_q8` (secondary) | 56.4% [51.7, 60.7] | +4.3 [+1.0, +7.7] | 0.11 [0.03, 0.19] | 58.3% / 53.8% | fail (below the shuffled-map max) |
| Gemma `replace` (reference) | 90.5% | +38.4 | 1 | | |
| Gemma `moveto` / `own` / text rewrite | 89.8% / 90.3% / 92.4% | | | | |
| unedited | 52.1% | | | | |

n = 2968 counted (prompt, target) pairs over 140 high-return prompts × 25 targets; 95% pair-bootstrap intervals.
Context, not part of the rule: Qwen3-8B's own `replace` at layer 12 follows 76.9% [73.3, 80.2] (unedited 54.4%,
text rewrite 80.0%).

**Reading.**
- **Qwen3-8B's horizon centroids, carried into Gemma 4 by a key that never saw a horizon, steer Gemma's choice
  about half as well as Gemma's own centroids** (share 0.53; the interval 0.40-0.66 spans "partial" and "strong").
  That is the main run's edit, site, layer, items and metric, so this ties Plato's cross-model result directly to the
  main run's headline.
- The margin over the nulls is wide (72.6% against at most 58.3% for any of 18 null draws, whose medians are 55.7%
  and 52.2%), but the formal p is only 0.1 per family, because K fell to 9. Say "above all 9 draws of each null
  family", not "p < 0.05".
- **`moveto_q8` barely works** (share 0.11), the reverse of what the precheck expected. moveto adds a difference of
  two mapped centroids; the key compresses differences (the precheck found the mapped curve 0.43× as steep), so the
  step is short. `replace` writes the whole mapped point, and the absolute position carries the horizon. Exploratory
  explanation, not tested.
- Expectation written before the run was "partial"; the point estimate landed at the strong/partial boundary.

## Reverse run (2026-12-06), §8

**Data:** `~/SPAR/results/bridgerev/bridge_rev/` (`Qwen3-8B/`, `phi-4/`, `Mistral-7B-Instruct-v0.3/`, `log.txt`).
Box `bridgerev`, A100 80 GB at $1.024/h, 21:33-23:38 UTC, every step exit 0, synced and destroyed by `down`.
Cost $2.32 of the $6 cap (`just burn` $123.64 → $125.96).

**Source:** the main run's own Gemma 4 layer-20 centroids (`centroids_m1.npz`) and the forward run's Gemma chat
anchors, both sha256-checked on the box. Keys chosen by the horizon-free rule only (chat anchors, word positions,
ridge linear map): Gemma L20 → Qwen3-8B L12 (held-out retrieval 0.90), → phi-4 L13 (0.90).
All 19 null pairs per family ran for both recipients (p floor 0.05).

| recipient | arm | follows target | minus unedited | share of the recipient's own effect | null max (shuffled map / key) | §5 |
|---|---|---:|---:|---:|---:|---|
| **Qwen3-8B** | **`replace_g4`** (primary) | **59.5%** [56.6, 62.4] | +5.1 [+3.1, +7.4] | **0.23** [0.15, 0.31] partial | 57.6% / 57.4% | **pass** (p = 0.05 each) |
| | `moveto_g4` | 63.8% [60.3, 67.2] | +9.4 [+6.7, +12.2] | 0.42 [0.31, 0.52] partial | 57.6% / 57.4% | pass |
| | own replace / own moveto / text / unedited | 76.9% / 75.7% / 80.0% / 54.4% | | 1 | | reference |
| **phi-4** | **`replace_g4`** (primary) | **69.8%** [66.4, 73.2] | +14.4 [+9.9, +19.5] | **0.40** [0.30, 0.50] partial | 62.3% / 57.2% | **pass** (p = 0.05 each) |
| | `moveto_g4` | 68.2% [64.8, 71.4] | +12.8 [+8.7, +17.0] | 0.36 [0.27, 0.45] partial | 62.3% / 57.2% | pass |
| | own replace / own moveto / text / unedited | 91.2% / 84.5% / 93.5% / 55.4% | | 1 | | reference |
| Mistral-7B | — | not run, not adapted (pbank has no end-of-turn token for it; decision recorded before launch) | | | | |

n = 2968 counted pairs per arm (140 high-return prompts × 25 targets, the main run's filters); 95% pair-bootstrap
intervals. **Inclusion rule holds for both** (own replace − unedited: Qwen3-8B +22.5 [18.3, 26.8], phi-4 +35.7
[31.2, 40.4]). Validity: " years" is the last edited token in every rewrite for both tokenizers.

**Reading.**
- **The main run's own Gemma 4 centroids, mapped by a key that never saw a horizon, steer two other models' choices
  above every one of 19 draws of each null family.** Transfer is partial in both: about a quarter (Qwen3-8B) and two
  fifths (phi-4) of each model's own centroid edit. phi-4, from a different developer than both Gemma and Qwen,
  takes more of it than Qwen does.
- **Qwen3-8B's primary margin is thin:** 59.5% against a best null of 57.6%. Real by the pre-registered rule, small
  in size. phi-4's margin is wider (69.8% against 62.3%).
- **The shuffled-map null sits above unedited in phi-4** (median 59.8% against 55.4%): writing any mapped Gemma
  centroid partly moves phi-4. The rule compares against that null, so the pass already accounts for it.
- **Direction asymmetry, exploratory:** forward (Qwen → Gemma) `replace` works and `moveto` barely does (0.53 against
  0.11); in reverse, `moveto` does as well as or better than `replace` (Qwen3-8B 0.42 against 0.23; phi-4 0.36
  against 0.40). Not explained; not tested.
- Expectation written before the run was "partial" for both; both landed there.

**Both directions together (for the report).** A linear key fit only on horizon-free text carries the main run's
centroid edit across model families in both directions: Qwen3-8B → Gemma 4 (share 0.53, above all 9 null draws per
family), Gemma 4 → Qwen3-8B (0.23) and Gemma 4 → phi-4 (0.40) (above all 19 per family, p = 0.05). All on the main
run's edit, site, items and metric. Partial, not full: each model's own centroids steer it better.
