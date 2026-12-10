"""The edit layer and the G3 layer for a new model, from a patch stage run on t0_s0 (never the test bank).

    python layer_rule.py <selection run dir> --out layers.json

The rules the main run's layers came from, applied to another model (CROSSMODEL_PLAN.md):

  site layer  the layer whose last-horizon-token mirror patch follows the donor most often on the selection half
              (smallest layer on a tie). Alan's rule for Qwen3-32B (PLAN2.md round 6: layer 40); on Gemma 4 31B's
              t0_s0 run it gives 20, the main run's layer.
  G3 layer    the middle (lower middle) of the layers whose all-token mirror patch follows the donor on >= 95% of
              the selection half (PLAN.md amendment 2: layers 1-26 on Gemma, so 13). If no layer reaches 95%, the
              layers within 95% of the best.

"Follows" is steer_horizon.py's flip share: among high-return selection-half items whose mirror donor prompt itself
reads the other way, the share whose patched readout has the donor prompt's sign. Also reports G1 (behaviour, the
report card's definition) on all the run's prompts: the precondition checked before the main stage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_card as rc  # noqa: E402

G3_SHARE = 0.95


def flip_profile(run: rc.Run, where: str) -> dict[int, float]:
    """{layer: flip share} of the mirror patch at `where` ("all" or "last" horizon tokens), x = 1."""
    yd = run.donor["mirror"]
    valid = run.keep & np.isfinite(yd) & ((yd > 0) != (run.y0 > 0))
    profile = {}
    for (arm, layer, w, x), y in run.patch.items():
        if arm == "mirror" and w == where and x == 1.0:
            ok = valid & np.isfinite(y)
            profile[layer] = float(((y > 0) == (yd > 0))[ok].mean()) if ok.any() else float("nan")
    return dict(sorted(profile.items()))


def choose(run_dir: Path) -> dict:
    sel = rc.Run(run_dir, exp="3", layer=0, subset="selection")
    last, every = flip_profile(sel, "last"), flip_profile(sel, "all")
    best = max(last.values())
    site = min(layer for layer, v in last.items() if v == best)
    high = sorted(layer for layer, v in every.items() if v >= G3_SHARE)
    if not high:
        high = sorted(layer for layer, v in every.items() if v >= G3_SHARE * max(every.values()))
    g1 = rc.gates(rc.Run(run_dir, exp="3", layer=0, subset="all"))["G1"]
    yd = sel.donor["mirror"]
    n_items = int((sel.keep & np.isfinite(yd) & ((yd > 0) != (sel.y0 > 0))).sum())
    return {"site_layer": site, "site_last_token_share": best, "g3_layer": high[(len(high) - 1) // 2],
            "g3_layers_at_or_above": high, "n_selection_items": n_items, "G1": g1,
            "last_token_profile": last, "all_token_profile": every}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="steer_horizon.py output directory with the patch stage's rows")
    p.add_argument("--out", type=Path, help="write the result as JSON here")
    a = p.parse_args(argv)
    r = choose(a.run)
    print(f"site layer {r['site_layer']} (last-token share {r['site_last_token_share']:.2f}); G3 layer {r['g3_layer']} "
          f"(middle of {r['g3_layers_at_or_above']}); {r['n_selection_items']} selection-half items")
    print("last token: " + " ".join(f"{k}:{v:.2f}" for k, v in r["last_token_profile"].items()))
    print("all tokens: " + " ".join(f"{k}:{v:.2f}" for k, v in r["all_token_profile"].items()))
    g = r["G1"]
    print(f"G1: far share {g['far_share_l_ge_0.1']:.3f} (l >= 0.1, n={g['n'][0]}) vs {g['far_share_l_le_-0.1']:.3f} "
          f"(l <= -0.1, n={g['n'][1]}): gap {100 * g['gap']:.1f} points, {'pass' if g['pass'] else 'FAIL'}")
    if a.out:
        a.out.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
