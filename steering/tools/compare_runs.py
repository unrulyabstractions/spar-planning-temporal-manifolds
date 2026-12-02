"""Compare two output directories of steer_horizon.py (or of the script it was moved from), file by file.

    python tools/compare_runs.py results/a results/b [--only-common] [--subset]

Used to check that a change to the code that should not change results does not (same machine: expect every
difference to be 0), and that a rerun on another machine reproduces a recorded run (expect small differences in y
and no changed signs away from 0).

  readout.jsonl      rows matched by (exp, arm, layer, x, where): rows only in one directory; per matched row the
                     largest |difference in y|, and how many items' y changed sign; over all rows the median and
                     95th percentile of |difference|, and the two values wherever the sign differs
  generation.jsonl   rows matched by (arm, layer): replies whose generated token ids differ
  items.jsonl        fields that differ (a field absent in one directory is listed once, not per item)
  centroids*.npz     largest |difference| per array
  meta*.json         numeric leaves that differ by more than 1e-9 relative, other leaves that differ; the fields
                     that describe the run rather than its results (times, commit, arguments, software) are skipped

--only-common: do not report rows or files present in only one directory. --subset: directory A may hold fewer
items than B (a --limit run): items are matched by uid and only A's are compared.
Exit status 1 if anything differs (rows missing on one side included, unless --only-common).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SKIP_META = {"started_utc", "finished_utc", "code_commit", "args", "model", "n_prompt_passes"}


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for k, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{k}]")
    else:
        yield prefix, obj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--only-common", action="store_true")
    p.add_argument("--subset", action="store_true")
    p.add_argument("--show", type=int, default=10, help="how many differing rows to list per file")
    args = p.parse_args()
    A, B = args.a, args.b
    n_diff = 0

    def report(msg: str, counts: bool = True) -> None:
        nonlocal n_diff
        n_diff += counts
        print("  " + msg)

    # items: which of B's items each of A's is
    ia, ib = read_jsonl(A / "items.jsonl"), read_jsonl(B / "items.jsonl")
    pos_b = {it["uid"]: k for k, it in enumerate(ib)}
    if not args.subset and [it["uid"] for it in ia] != [it["uid"] for it in ib]:
        raise SystemExit(f"the two runs are over different items ({len(ia)} and {len(ib)}); --subset if A is a --limit run")
    missing = [it["uid"] for it in ia if it["uid"] not in pos_b]
    if missing:
        raise SystemExit(f"{len(missing)} of A's items are not in B, e.g. {missing[:3]}")
    to_b = [pos_b[it["uid"]] for it in ia]
    print(f"items.jsonl: {len(ia)} items in A, {len(ib)} in B")
    fields = {}
    for it, k in zip(ia, to_b):
        for key in sorted(set(it) | set(ib[k])):
            if it.get(key, "<absent>") != ib[k].get(key, "<absent>"):
                fields.setdefault(key, []).append(it["uid"])
    for key, uids in fields.items():
        only = "absent in A" if key not in ia[0] else "absent in B" if key not in ib[0] else "differs"
        report(f"field {key!r} {only} for {len(uids)} items, e.g. {uids[0]}")

    # readout
    key_r = lambda r: (r["exp"], r["arm"], r["layer"], r["x"], r["where"])
    ra = {key_r(r): r for r in read_jsonl(A / "readout.jsonl")}
    rb = {key_r(r): r for r in read_jsonl(B / "readout.jsonl")}
    common = [k for k in ra if k in rb]
    print(f"readout.jsonl: {len(ra)} rows in A, {len(rb)} in B, {len(common)} in both")
    if not args.only_common:
        for name, only in (("A", [k for k in ra if k not in rb]), ("B", [k for k in rb if k not in ra])):
            if only:
                report(f"{len(only)} rows only in {name}, e.g. {only[:3]}")
    worst, n_rows, n_flips, n_values, shown = 0.0, 0, 0, 0, 0
    all_d, flipped = [], []          # every |dy|; (y in A, y in B) where the sign differs
    for k in common:
        ya, yb = ra[k]["y"], [rb[k]["y"][j] for j in to_b]
        if [v is None for v in ya] != [v is None for v in yb]:
            report(f"{k}: the two rows cover different items")
            continue
        d = [abs(u - v) for u, v in zip(ya, yb) if u is not None]
        flips = sum((u > 0) != (v > 0) for u, v in zip(ya, yb) if u is not None)
        n_values += len(d)
        all_d += d
        flipped += [(u, v) for u, v in zip(ya, yb) if u is not None and (u > 0) != (v > 0)]
        n_flips += flips
        if d and max(d) > 0:
            n_rows += 1
            worst = max(worst, max(d))
            if shown < args.show:
                shown += 1
                print(f"  {k}: max |dy| {max(d):.4g}, {flips} of {len(d)} signs differ")
    print(f"  {n_values} values compared: {n_rows} of {len(common)} rows differ; largest |dy| {worst:.4g}; {n_flips} signs differ")
    if n_rows:
        print(f"  |dy|: median {np.median(all_d):.4g}, 95th percentile {np.quantile(all_d, 0.95):.4g}; "
              f"where the sign differs, (y in A, y in B): {[(round(u, 3), round(v, 3)) for u, v in flipped[:args.show]]}")
    n_diff += n_rows

    # generation
    if (A / "generation.jsonl").exists() and (B / "generation.jsonl").exists():
        ga = {(r["arm"], r["layer"]): r for r in read_jsonl(A / "generation.jsonl")}
        gb = {(r["arm"], r["layer"]): r for r in read_jsonl(B / "generation.jsonl")}
        common = [k for k in ga if k in gb]
        print(f"generation.jsonl: {len(ga)} rows in A, {len(gb)} in B, {len(common)} in both")
        if not args.only_common:
            for name, only in (("A", [k for k in ga if k not in gb]), ("B", [k for k in gb if k not in ga])):
                if only:
                    report(f"{len(only)} rows only in {name}, e.g. {only[:3]}")
        for k in common:
            pa, pb = ga[k]["replies"], [gb[k]["replies"][j] for j in to_b]
            ids = sum((u or {}).get("generated_ids") != (v or {}).get("generated_ids") for u, v in zip(pa, pb))
            choice = sum((u or {}).get("choice") != (v or {}).get("choice") for u, v in zip(pa, pb))
            if ids or choice:
                report(f"{k}: {ids} of {len(pa)} replies differ in their tokens, {choice} in the parsed choice")

    # centroids and meta
    for fa in sorted(A.glob("centroids*.npz")):
        if not (B / fa.name).exists():
            if not args.only_common:
                report(f"{fa.name} only in A")
            continue
        za, zb = np.load(fa), np.load(B / fa.name)
        d = {k: float(np.abs(za[k].astype(np.float64) - zb[k].astype(np.float64)).max()) if za[k].shape == zb[k].shape else float("inf")
             for k in za.files if k in zb.files}
        print(f"{fa.name}: arrays {sorted(d)}; largest |difference| {max(d.values()):.4g}")
        if max(d.values()) > 0 or set(za.files) != set(zb.files):
            report(f"{fa.name} differs: {d}; arrays only in one: {sorted(set(za.files) ^ set(zb.files))}")
    for fa in sorted(A.glob("meta*.json")):
        if not (B / fa.name).exists():
            if not args.only_common:
                report(f"{fa.name} only in A")
            continue
        ma = dict(leaves({k: v for k, v in json.loads(fa.read_text()).items() if k not in SKIP_META}))
        mb = dict(leaves({k: v for k, v in json.loads((B / fa.name).read_text()).items() if k not in SKIP_META}))
        bad, worst_rel = [], 0.0
        for k in sorted(set(ma) | set(mb)):
            u, v = ma.get(k, "<absent>"), mb.get(k, "<absent>")
            if isinstance(u, (int, float)) and isinstance(v, (int, float)) and not isinstance(u, bool):
                rel = abs(u - v) / max(abs(u), abs(v), 1e-300) if u != v and not (u != u and v != v) else 0.0
                worst_rel = max(worst_rel, rel)
                if rel > 1e-9:
                    bad.append((k, u, v))
            elif u != v:
                bad.append((k, u, v))
        print(f"{fa.name}: {len(ma)} values in A, {len(mb)} in B; largest relative difference of a number {worst_rel:.3g}")
        for k, u, v in bad[:args.show]:
            report(f"{k}: {u!r} in A, {v!r} in B")
        n_diff += max(0, len(bad) - args.show)

    print("IDENTICAL" if n_diff == 0 else f"{n_diff} DIFFERENCES")
    sys.exit(1 if n_diff else 0)


if __name__ == "__main__":
    main()
