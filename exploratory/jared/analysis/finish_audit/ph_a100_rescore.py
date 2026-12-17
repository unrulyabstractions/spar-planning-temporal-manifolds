"""Public health on one GPU type: rescore replace, no edit and text with every readout from an A100.

The evals2 rerun card mixes the H100 run's replace / no-edit rows (copied by unitfix_seed.py) with the A100
rerun's text rows. The bridge run (A100) measured Gemma's own replace and the unedited model on the same 160
prompts, and its year-prompt text rows are bit-identical to the rerun's, so bridge replace/none + rerun text is an
all-A100 reading. Uses report_card.py's Run and Scorer unchanged.

Usage: python ph_a100_rescore.py H100_RUN A100_RERUN BRIDGE_RUN
"""
import sys

import numpy as np

import sys as _sys
from pathlib import Path as _Path

# report_card.py is main_experiment's scorer, used unchanged
_sys.path.insert(0, str(_Path(__file__).resolve().parents[4] / "experiments" / "main_experiment"))
from report_card import Run, Scorer, Stat

h100_dir, rerun_dir, bridge_dir = sys.argv[1:4]
rerun = Run(rerun_dir, "m1", 20, subset="all")        # text: A100; replace, none: copied from the H100 run
h100 = Run(h100_dir, "m1", 20, subset="all")          # everything H100, text before the unit fix
bridge = Run(bridge_dir, "pk", 20, subset="all")      # replace (Gemma's own centroids), none: A100

units = np.array([q["unit"] for q in rerun.items])
year = np.isin(units, ["year", "years"])


def reading(name, replace_y, none_y, text_y, keep_mask):
    ts = sorted(set(rerun.targets("text")))
    rerun.rows[("replace_x", 20)] = {t: replace_y[i] for i, t in enumerate(ts)}
    rerun.rows[("none_x", 20)] = {t: none_y for t in ts}
    rerun.rows[("text_x", None)] = {t: text_y[i] for i, t in enumerate(ts)}
    sc = Scorer(rerun, B=2000, seed=0, margin=0.2)
    keep = rerun.keep & keep_mask
    f = {a: sc.follows(a, ts, keep=keep) for a in ("replace_x", "none_x", "text_x")}
    out = [f"{name:44s}"]
    out += [f"{a[:-2]} {Stat.of(f[a]).pct()}" for a in f]
    out += [f"rep-none {Stat.of(f['replace_x'] - f['none_x']).pts()}",
            f"rep-text {Stat.of(f['replace_x'] - f['text_x']).pts()}"]
    print(" | ".join(out))


ts = sorted(rerun.targets("text"))
Ytext_a100 = rerun.Y("text", ts)
Ytext_h100 = h100.Y("text", ts)
Yrep_h100, y0_h100 = h100.Y("replace", ts), h100.y0
Yrep_a100, y0_a100 = bridge.Y("replace", ts), bridge.y0
for label, mask in (("years", year), ("all units", np.ones_like(year))):
    print(f"--- {label}")
    if label == "years":
        reading("all H100 (before-fix card)", Yrep_h100, y0_h100, Ytext_h100, mask)
    reading("mixed: H100 replace/none + A100 text (rerun card)", Yrep_h100, y0_h100, Ytext_a100, mask)
    reading("all A100: bridge replace/none + rerun text", Yrep_a100, y0_a100, Ytext_a100, mask)
