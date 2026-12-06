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

## Reverse run (§8)

Not run yet: Gemma 4's main-run centroids into Qwen3-8B, phi-4 and Mistral-7B ($6 cap).
