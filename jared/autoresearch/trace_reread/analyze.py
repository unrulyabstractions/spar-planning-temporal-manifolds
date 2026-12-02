"""Tables for trace_reread's REPORT (SPEC.md): per set and condition, odd y (order-balanced, pair-bootstrap CI), its
share of C, dy per sign against the noop, on all and on natural items; the consistency gate; B against its random
nulls; the pre-registered comparisons (A vs SHAM, A_last vs A_first, C - B - D).

Usage (mp env, from this directory): python analyze.py [results dir, default ~/SPAR/results/trace/trace_reread]
Writes analysis.json next to the results and prints markdown.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
B = 2000
SEED = 0


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def load_plan(name):
    with gzip.open(HERE / "inputs" / f"plan_{name}.json.gz", "rt") as f:
        plan = json.load(f)
    for c in plan["conditions"]:
        c.pop("rows")
    return plan


class Set:
    """One set's readouts as arrays over its items (plan order): y[cond] = {+1: [...], -1: [...]} or {0: [...]}."""

    def __init__(self, name, res_dir, base_from=None):
        self.name, self.plan = name, load_plan(name)
        self.uids = self.plan["uids"]
        items = {it["uid"]: it for it in read_jsonl(ROOT / self.plan["items"])}
        self.items = [items[u] for u in self.uids]
        self.y = {}
        for f in sorted((res_dir / name).glob("*.jsonl")):
            by = {}
            for r in read_jsonl(f):
                by.setdefault(r["sign"], {})[r["uid"]] = r["y"]
            self.y[f.stem] = {s: np.array([v.get(u, np.nan) for u in self.uids]) for s, v in by.items()}
        if "base" not in self.y and base_from is not None:     # S1-S3: the same noop sequences as P
            self.y["base"] = base_from.y["base"]
        fz = self.plan["forced"]
        self.forced_noop = np.array([fz["noop"][u] for u in self.uids])
        self.natural = ~self.forced_noop & ~np.array([fz["+"][u] for u in self.uids]) & \
            ~np.array([fz["-"][u] for u in self.uids])
        pairs = {}
        for i, it in enumerate(self.items):
            pairs.setdefault(it["pair_id"], []).append(i)
        self.clusters = list(pairs.values())

    def odd(self, cond):
        y = self.y[cond]
        return (y[1] - y[-1]) / 2


def meaning(odd, mask, idx_clusters):
    """Order-balanced mean of odd over complete pairs (both orders in mask), as analyze.arm_stats' meaning."""
    vals = [odd[c].mean() for c in idx_clusters if len(c) == 2 and mask[c].all() and np.isfinite(odd[c]).all()]
    return float(np.mean(vals)) if vals else np.nan


def boot(s: Set, fn, mask):
    """fn(cluster list) on the full data and on B pair-cluster resamples (same resamples for every call)."""
    rng = np.random.default_rng(SEED)
    picks = [rng.integers(0, len(s.clusters), len(s.clusters)) for _ in range(B)]
    full = fn([np.array(c) for c in s.clusters], mask)
    draws = np.array([fn([np.array(s.clusters[k]) for k in pick], mask) for pick in picks])
    return full, draws


def ci(draws):
    d = draws[np.isfinite(draws)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) > 0.9 * B else None


def fmt(v, c=None):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:+.2f}" + (f" [{c[0]:+.2f}, {c[1]:+.2f}]" if c else "")


def describe(s: Set, conds, subset_name, mask):
    """Per condition: odd y with CI, share of C with CI, dy per sign against base."""
    have = [c for c in conds if c in s.y and c != "base"]
    odd = {c: s.odd(c) for c in have}
    res = {}
    c_full, c_draws = boot(s, lambda cl, m: meaning(odd["C"], m, cl), mask) if "C" in odd else (np.nan, None)
    for c in have:
        full, draws = boot(s, lambda cl, m, c=c: meaning(odd[c], m, cl), mask)
        r = {"odd": full, "ci": ci(draws), "n_items": int(mask.sum())}
        if c_draws is not None:
            r["share_of_C"] = full / c_full
            r["share_ci"] = ci(draws / c_draws)
        if "base" in s.y:
            for sign in (1, -1):
                dy = (s.y[c][sign] - s.y["base"][0])[mask]
                rng = np.random.default_rng(SEED)
                bs = [dy[rng.integers(0, len(dy), len(dy))].mean() for _ in range(B)]
                r[f"dy{'+' if sign > 0 else '-'}"] = (float(dy.mean()), ci(np.array(bs)))
        res[c] = r
    return res


def paired_diff(s: Set, a, b, mask):
    oa, ob = s.odd(a), s.odd(b)
    full, draws = boot(s, lambda cl, m: meaning(oa, m, cl) - meaning(ob, m, cl), mask)
    return full, ci(draws)


def main():
    res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/Jared/SPAR/results/trace/trace_reread")
    out = {}
    P = Set("P", res_dir)
    sets = {"P": P}
    for name in ("S1", "S2", "S3", "S4"):
        if (res_dir / name).exists():
            sets[name] = Set(name, res_dir, base_from=P if name != "S4" else None)
    order = ["A", "A_first", "A_last", "SHAM", "B", "B_text", "C", "D", "E", "C_rev", "D_rev"]
    for name, s in sets.items():
        o = out[name] = {"plan": {k: s.plan[k] for k in ("patch", "layer")}}
        # consistency gate: base and C against the stored readouts
        stored = s.plan["stored_y"]
        gate = {}
        if "base" in s.y and name in ("P", "S4"):
            gate["base_median_abs_dy"] = float(np.nanmedian(np.abs(s.y["base"][0] - np.array([stored["noop"][u] for u in s.uids]))))
        if "C" in s.y:
            st = {sg: np.array([stored["+" if sg > 0 else "-"][u] for u in s.uids], float) for sg in (1, -1)}
            gate["C_median_abs_dy"] = float(np.nanmedian(np.abs(np.concatenate([s.y["C"][sg] - st[sg] for sg in (1, -1)]))))
            gate["C_odd_stored"] = meaning((st[1] - st[-1]) / 2, np.ones(len(s.uids), bool), [np.array(c) for c in s.clusters])
            gate["C_odd_rerun"] = meaning(s.odd("C"), np.ones(len(s.uids), bool), [np.array(c) for c in s.clusters])
        o["gate"] = gate
        print(f"\n## {name}: {s.plan['patch']} L{s.plan['layer']}  gate {json.dumps({k: round(v, 3) for k, v in gate.items()})}")
        print(f"items {len(s.uids)}, natural {int(s.natural.sum())}, noop forced {int(s.forced_noop.sum())}")
        for subset, mask in (("all", np.ones(len(s.uids), bool)), ("natural", s.natural),
                             ("noop forced", s.forced_noop)):
            d = describe(s, order + [c for c in s.y if c.startswith("B_null")], subset, mask)
            o[subset] = d
            print(f"\n### {name}, {subset} items (n {int(mask.sum())})\n")
            print("| condition | odd y | share of C | dy + | dy − |\n|---|---|---|---|---|")
            for c in order:
                if c in d:
                    r = d[c]
                    print(f"| {c} | {fmt(r['odd'], r['ci'])} | {fmt(r.get('share_of_C', np.nan), r.get('share_ci'))} | "
                          f"{fmt(*r['dy+']) if 'dy+' in r else ''} | {fmt(*r['dy-']) if 'dy-' in r else ''} |")
            nulls = [d[c]["odd"] for c in d if c.startswith("B_null")]
            if nulls and "B" in d:
                k = sum(abs(v) >= abs(d["B"]["odd"]) for v in nulls)
                o[subset]["B_vs_nulls"] = {"nulls": nulls, "rank_p": (1 + k) / (len(nulls) + 1),
                                           "null_abs_max": float(np.max(np.abs(nulls)))}
                print(f"\nB vs {len(nulls)} random-direction nulls: nulls' odd y {', '.join(f'{v:+.2f}' for v in nulls)}; "
                      f"rank p {(1 + k) / (len(nulls) + 1):.2f}")
            comps = {}
            for a, b in (("A", "SHAM"), ("A_last", "A_first"), ("C", "B"), ("C", "D"), ("C", "C_rev"), ("D", "A")):
                if a in s.y and b in s.y:
                    comps[f"{a} - {b}"] = paired_diff(s, a, b, mask)
            if all(c in s.y for c in ("B", "C", "D")):
                ob, oc, od = s.odd("B"), s.odd("C"), s.odd("D")
                full, draws = boot(s, lambda cl, m: meaning(oc, m, cl) - meaning(ob, m, cl) - meaning(od, m, cl), mask)
                comps["C - B - D (interaction)"] = (full, ci(draws))
            o[subset]["paired"] = comps
            print("\n" + "; ".join(f"{k}: {fmt(v, c)}" for k, (v, c) in comps.items()))
    (res_dir / "analysis.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
