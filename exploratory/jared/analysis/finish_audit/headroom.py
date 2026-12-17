"""Headroom per eval-type bank: how often does the text rewrite itself follow the target, by kind of pair?

Kinds: crossing towards far (target puts the far delay inside the horizon, the prompt's own horizon did not),
crossing towards near, and same-side. Also the far delays of the counted high-return pairs, and the text rewrite's
far share when the target makes far fit (the check that "high-return" means "far is chosen when it fits").

Usage: python headroom.py RUN [RUN ...]   (runs scored after the unit fix)
"""
import sys
from collections import Counter

import numpy as np

import sys as _sys
from pathlib import Path as _Path

# report_card.py is main_experiment's scorer, used unchanged
_sys.path.insert(0, str(_Path(__file__).resolve().parents[4] / "experiments" / "main_experiment"))
from report_card import Run, Scorer, Stat

for d in sys.argv[1:]:
    run = Run(d, "m1", 20, subset="all")
    sc = Scorer(run, B=2000, seed=0, margin=0.2)
    ts = run.targets("text")
    eff = sc.eff(ts)                                    # target - log10(far delay), per (target, prompt)
    own_side = (run.l > 0)[None, :]                     # prompt's own horizon already lets far fit
    cross_far = (eff > 0) & ~own_side
    cross_near = (eff < 0) & own_side
    same = (eff > 0) == own_side
    print(f"=== {d.rstrip('/').split('/')[-1]}")
    counted = sc.counted(ts, None, run.Y("text", ts))
    print("  counted pairs:", int(counted.sum()), "| towards far", int((counted & cross_far).sum()),
          "| towards near", int((counted & cross_near).sum()), "| same side", int((counted & same).sum()))
    dfar = Counter(np.round(10 ** run.dlog[run.keep], 3))
    print("  far delays of high-return prompts (years: count):", dict(sorted(dfar.items())))
    for arm in ("none", "text", "replace"):
        cells = []
        for label, extra in (("towards far", cross_far), ("towards near", cross_near), ("same side", same)):
            cells.append(f"{label} {Stat.of(sc.follows(arm, ts, extra=extra)).pct()}")
        print(f"  {arm:8s}", " | ".join(cells))
    # far share under text when the target makes far fit, high-return prompts (should be near 100%)
    y = run.Y("text", ts)
    ok = counted & (eff > 0)
    by_t = [(t, np.mean(y[i][ok[i]] > 0), int(ok[i].sum())) for i, t in enumerate(ts) if ok[i].sum() >= 10]
    print("  text far share when far fits, by target (log10 yrs: share, n):",
          ", ".join(f"{t:+.1f}: {s:.0%} ({n})" for t, s, n in by_t))
