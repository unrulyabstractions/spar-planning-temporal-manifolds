"""Curve vs line by distance from the decision boundary, on the main run and the unit-fixed eval-type banks.

Bands of |target - log10(far delay)| as in the explainer and jared/analysis/curve_vs_line.py: 0.2-0.4, 0.4-0.6,
0.6-0.9, 0.9-1.3, >= 1.3 decades. Exploratory (post hoc on every bank).

Usage: python bands_transfer.py RUN:EXP:LAYER[:A,B[,C...]] [...]

The optional fourth field names the arms to band (default replace,fitline); the first two are differenced (A - B).
text and none are always printed. The Plato bridge uses it for replace,replace_q8 (Gemma's own centroids vs Qwen3-8B's
mapped into Gemma), added 2026-12-10, also exploratory.
"""
import sys

import numpy as np

import sys as _sys
from pathlib import Path as _Path

# report_card.py is main_experiment's scorer, used unchanged
_sys.path.insert(0, str(_Path(__file__).resolve().parents[4] / "experiments" / "main_experiment"))
from report_card import Run, Scorer, Stat

BANDS = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 3.0)]
for spec in sys.argv[1:]:
    d, exp, layer, *arm_field = spec.split(":")
    arms = arm_field[0].split(",") if arm_field else ["replace", "fitline"]
    run = Run(d, exp, int(layer), subset="all")
    sc = Scorer(run, B=2000, seed=0, margin=0.2)
    ts = sorted(set.intersection(*(set(run.targets(a)) for a in arms + ["text"])))
    E = np.abs(sc.eff(ts))
    print(f"=== {d.rstrip('/').split('/')[-1]} ({len(ts)} targets)")
    print("  " + " | ".join(f"{lo}-{hi}" for lo, hi in BANDS))
    rows = {}
    for arm in ["text"] + arms + ["none"]:
        rows[arm] = [sc.follows(arm, ts, extra=(E >= lo - 1e-9) & (E < hi - 1e-9)) for lo, hi in BANDS]
        print(f"  {arm:8s}", " | ".join(Stat.of(v).pct() for v in rows[arm]))
    a, b = arms[:2]
    label = "rep-fit " if arm_field == [] else f"{a} - {b}"
    print(f"  {label}", " | ".join(Stat.of(ya - yb).pts() for ya, yb in zip(rows[a], rows[b])))
    n = [int(sc.counted(ts, None, run.Y(a, ts))[(E >= lo - 1e-9) & (E < hi - 1e-9)].sum()) for lo, hi in BANDS]
    print("  n       ", n)
