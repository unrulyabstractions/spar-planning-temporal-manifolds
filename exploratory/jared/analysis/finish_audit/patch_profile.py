"""Mirror-patch follow share by layer and position set (all / number / last), main run, prompts whose mirror reads
differently (the G3 population). Checks the localisation numbers quoted in the report (Section 5.1).

Usage: python patch_profile.py RUN_DIR
"""
import sys

import numpy as np

import sys as _sys
from pathlib import Path as _Path

# report_card.py is main_experiment's scorer, used unchanged
_sys.path.insert(0, str(_Path(__file__).resolve().parents[4] / "experiments" / "main_experiment"))
from report_card import Run

run = Run(sys.argv[1], "m1", 20, subset="all")
y0, ym = run.y0, run.donor["mirror"]
valid = np.isfinite(ym) & (np.sign(ym) != np.sign(y0))
print("prompts with a mirror that reads differently:", int(valid.sum()))
for where in ("all", "number", "last"):
    layers = sorted(k[1] for k in run.patch if k[0] == "mirror" and k[2] == where and k[3] == 1.0)
    cells = []
    for L in layers:
        y = run.patch[("mirror", L, where, 1.0)]
        ok = valid & np.isfinite(y)
        cells.append(f"{L}:{np.mean(np.sign(y[ok]) == np.sign(ym[ok])):.2f}")
    print(f"{where:7s}", " ".join(cells))
