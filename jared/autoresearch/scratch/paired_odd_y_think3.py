"""Paired odd-y difference between two arms on the same items: per item (y+ - y-)/2 of arm A minus arm B,
mean with a 95% pair bootstrap (pair = uid before the first '-')."""
import json, sys
import numpy as np
from pathlib import Path

def odd(d, arm):
    ys = {}
    for s in "+-":
        for line in open(Path(d) / "gencheck" / f"{arm}{s}.jsonl"):
            r = json.loads(line)
            if r["y"] is not None:
                ys.setdefault(r["uid"], {})[s] = r["y"]
    return {u: (v["+"] - v["-"]) / 2 for u, v in ys.items() if len(v) == 2}

def paired(da, a, db, b, B=4000):
    A, Bm = odd(da, a), odd(db, b)
    uids = sorted(set(A) & set(Bm))
    diff = np.array([A[u] - Bm[u] for u in uids])
    pairs = sorted({u.split("-")[0] for u in uids})
    idx = {p: [i for i, u in enumerate(uids) if u.split("-")[0] == p] for p in pairs}
    rng = np.random.default_rng(0)
    boots = [np.mean(np.concatenate([diff[idx[p]] for p in rng.choice(pairs, len(pairs))])) for _ in range(B)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{a} [{Path(da).name}] - {b} [{Path(db).name}]: {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] "
          f"(A {np.mean([A[u] for u in uids]):+.2f}, B {np.mean([Bm[u] for u in uids]):+.2f}, n {len(uids)})")

T3, M = "/home/Jared/SPAR/results/t3/think3", "/home/Jared/SPAR/results/t2/think2/M"
for k in (2, 4, 8, 16):
    paired(f"{T3}/R", f"patch:dpc{k}@horizon", M, "patch:full@horizon")
paired(f"{T3}/R", "patch:complement:dpc4@horizon", M, "patch:full@horizon")
paired(f"{T3}/R", "patch:meandelta@horizon", M, "patch:full@horizon")
paired(f"{T3}/L8", "patch:full@horizon", M, "patch:full@horizon")
paired(f"{T3}/L24", "patch:full@horizon", M, "patch:full@horizon")
for t in ("city_values", "public_health", "coding_agent"):
    paired(f"{T3}/et/{t}", "patch:dpc4@horizon", f"{T3}/et/{t}", "patch:full@horizon")
