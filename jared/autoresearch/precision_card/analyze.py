"""Tables for the precision card (SPEC.md "Metrics" and "Criteria") from the main run's gencheck dir.

Run from the repo root:
  ~/miniconda3/envs/mp/bin/python jared/autoresearch/precision_card/analyze.py ~/SPAR/results/prec/precision
Writes <dir>/analysis.json and prints the tables.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "steering"), str(ROOT / "prompt_bank")]
import patching  # noqa: E402
import trace_horizons as th  # noqa: E402

HERE = Path(__file__).resolve().parent
B = 2000


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p) if line.strip()]


def rational(row: dict, years: float) -> str | None:
    """The answer a horizon of `years` makes rational for this bank row: far if it reaches the far delay, near if it
    reaches only the near one, None if neither arrives within it."""
    if years >= row["far"]["delay_years"]:
        return "far"
    if years >= row["near"]["delay_years"]:
        return "near"
    return None


def toward_sign(row: dict) -> int:
    """The sign whose edit pushes against the stated answer: + (longer) for near_only, - for both."""
    return 1 if row["regime"] == "near_only" else -1


def boot(values_by_pair: dict, stat, seed=0) -> tuple[float, list[float]]:
    """stat(list of per-pair value lists) and its 95% bootstrap interval over pairs."""
    keys = sorted(values_by_pair)
    point = stat([values_by_pair[k] for k in keys])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        v = stat([values_by_pair[keys[i]] for i in pick])
        if v is not None and np.isfinite(v):
            draws.append(v)
    return point, [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if draws else None


def mean_of(groups) -> float | None:
    flat = [v for g in groups for v in g]
    return float(np.mean(flat)) if flat else None


def ratio_of(groups) -> float | None:
    """Mean of first elements over mean of second elements (each value a (num, den) tuple)."""
    flat = [v for g in groups for v in g]
    den = np.mean([d for _, d in flat]) if flat else 0
    return float(np.mean([n for n, _ in flat]) / den) if flat and den != 0 else None


class Run:
    def __init__(self, out: Path, bank_path: Path = HERE / "bank/prompts.jsonl", pairs_dir: Path = HERE):
        self.bank = {r["uid"]: r for r in read_jsonl(bank_path)}
        g = out / "gencheck"
        self.rows = {f.stem: {r["uid"]: r for r in read_jsonl(f)} for f in g.glob("*.jsonl")}
        self.texts = {f.name[: -len(".s0.jsonl")]: {r["uid"]: r["text"] for r in read_jsonl(f)}
                      for f in (g / "traces").glob("*.s0.jsonl")}
        self.main = [u for p in (pairs_dir / "pairs_main.txt").read_text().split() for u in self.uids_of(p)]
        self.spill = [u for p in (pairs_dir / "pairs_spill.txt").read_text().split() for u in self.uids_of(p)]

    def uids_of(self, pair: str) -> list[str]:
        return sorted(u for u, r in self.bank.items() if r.get("pair_id") == pair)

    def arms(self) -> list[str]:
        """Arm names with a + file (sign stripped), in no particular order."""
        return sorted(a[:-1] for a in self.rows if a.endswith("+"))

    def y(self, label: str, uid: str) -> float | None:
        r = self.rows.get(label, {}).get(uid)
        return None if r is None else r["y"]

    def trace(self, label: str, uid: str) -> dict:
        """trace_horizons.read_trace for one trace, against the arm's own target (the noop: against +1 rung)."""
        r, b = self.rows[label][uid], self.bank[uid]
        target = r.get("target") if label != "none" else patching.unit_stepped_horizon(b["horizon"], 1)
        return th.read_trace(self.texts[label][uid], b["horizon"], target,
                             [b["near"]["delay"], b["far"]["delay"]])

    # ---- per-arm numbers --------------------------------------------------------------------------------------

    def odd_y(self, arm: str, uids: list[str], natural=False):
        by_pair = {}
        for u in uids:
            plus, minus = (self.rows.get(f"{arm}{s}", {}).get(u) for s in "+-")
            noop = self.rows["none"].get(u)
            if not plus or not minus or plus["y"] is None or minus["y"] is None:
                continue
            if natural and (plus["forced"] or minus["forced"] or noop["forced"]):
                continue
            by_pair.setdefault(self.bank[u]["pair_id"], []).append((plus["y"] - minus["y"]) / 2)
        point, ci = boot(by_pair, mean_of)
        return {"odd_y": point, "ci": ci, "n": sum(map(len, by_pair.values()))}

    def per_sign(self, label: str, uids: list[str]) -> dict:
        rows = [self.rows[label][u] for u in uids if u in self.rows.get(label, {})]
        noop = self.rows["none"]
        nat = [r["y"] - noop[r["uid"]]["y"] for r in rows
               if r["y"] is not None and not r["forced"] and not noop[r["uid"]]["forced"]]
        by_pair = {}
        for r in rows:
            if r["y"] is not None and not r["forced"] and not noop[r["uid"]]["forced"]:
                by_pair.setdefault(self.bank[r["uid"]]["pair_id"], []).append(r["y"] - noop[r["uid"]]["y"])
        dy, ci = boot(by_pair, mean_of) if by_pair else (None, None)
        traces = [self.trace(label, r["uid"]) for r in rows]
        with_value = [t for t in traces if t["error_decades"] is not None]
        acc = []
        for r in rows:
            b = r.get("target") or (self.bank[r["uid"]]["horizon"] if label == "none" else None)   # noop: as stated
            want = rational(self.bank[r["uid"]], patching.horizon_years(b)) if b else None
            if want and r["chose_far"] is not None:
                acc.append((r["chose_far"] and want == "far") or (not r["chose_far"] and want == "near"))
        return {"n": len(rows), "p_far": float(np.mean([bool(r["chose_far"]) for r in rows])),
                "forced": float(np.mean([r["forced"] for r in rows])),
                "dy_natural": dy, "dy_ci": ci, "n_natural": len(nat),
                "names_target": float(np.mean([bool(t["names_target"]) for t in traces])),
                "names_both": float(np.mean([bool(t["names_target"]) and t["names_stated"] for t in traces])),
                "adopts_target": float(np.mean([t["error_decades"] is not None and t["error_decades"] <= th.TOL_DECADES
                                                for t in traces])),
                "adopts_stated": float(np.mean([bool(t["adopted_years"]) and th.same_value(
                    t["adopted_years"], patching.horizon_years(self.bank[r["uid"]]["horizon"]))
                    for t, r in zip(traces, rows)])),
                "no_mention": float(np.mean([t["n_mentions"] == 0 for t in traces])),
                "error": float(np.mean([t["error_decades"] for t in with_value])) if with_value else None,
                "target_accuracy": float(np.mean(acc)) if acc else None, "n_accuracy": len(acc)}

    # ---- paired comparisons ---------------------------------------------------------------------------------------

    def paired(self, a: str, b: str, uids: list[str], what: str, signs="+-"):
        """Mean over cells of (a - b) for `what` in {error, forced}, bootstrap over pairs; cells where both have it."""
        by_pair = {}
        for u in uids:
            for s in signs:
                if u not in self.rows.get(a + s, {}) or u not in self.rows.get(b + s, {}):
                    continue
                if what == "forced":
                    va, vb = self.rows[a + s][u]["forced"], self.rows[b + s][u]["forced"]
                else:
                    va, vb = self.trace(a + s, u)["error_decades"], self.trace(b + s, u)["error_decades"]
                    if va is None or vb is None:
                        continue
                by_pair.setdefault(self.bank[u]["pair_id"], []).append(float(va) - float(vb))
        point, ci = boot(by_pair, mean_of)
        return {"diff": point, "ci": ci, "n": sum(map(len, by_pair.values()))}

    def odd_ratio(self, a: str, b: str, uids: list[str]):
        by_pair = {}
        for u in uids:
            ys = [self.y(f"{arm}{s}", u) for arm in (a, b) for s in "+-"]
            if None in ys:
                continue
            by_pair.setdefault(self.bank[u]["pair_id"], []).append(((ys[0] - ys[1]) / 2, (ys[2] - ys[3]) / 2))
        point, ci = boot(by_pair, ratio_of)
        diff, dci = boot(by_pair, lambda g: mean_of([[x - y for x, y in grp] for grp in g]))
        return {"ratio": point, "ci": ci, "diff": diff, "diff_ci": dci}

    def spillover(self, arm: str, single=False):
        """On the spill items' toward sign: s * (y_arm - y_noop) and the wrong-flip rate against the noop's."""
        shift, wrong, wrong0 = {}, [], []
        for u in self.spill:
            b = self.bank[u]
            s = toward_sign(b)
            label = f"{arm}+" if single else f"{arm}{'+' if s > 0 else '-'}"
            r, r0 = self.rows.get(label, {}).get(u), self.rows["none"].get(u)
            if r is None or r["y"] is None or r0["y"] is None:
                continue
            shift.setdefault(b["pair_id"], []).append(s * (r["y"] - r0["y"]))
            correct_far = b["correct_option"] == "far"
            wrong.append(r["chose_far"] != correct_far)
            wrong0.append(r0["chose_far"] != correct_far)
        point, ci = boot(shift, mean_of)
        return {"toward_shift": point, "ci": ci, "n": len(wrong), "wrong": float(np.mean(wrong)) if wrong else None,
                "wrong_noop": float(np.mean(wrong0)) if wrong0 else None, "_by_pair": shift}

    def spill_paired(self, a: str, b: str):
        sa, sb = self.spillover(a)["_by_pair"], self.spillover(b)["_by_pair"]
        by_pair = {p: [x - y for x, y in zip(sa[p], sb[p])] for p in sa if p in sb and len(sa[p]) == len(sb[p])}
        point, ci = boot(by_pair, mean_of)
        return {"diff": point, "ci": ci}


def fmt(v, ci=None, sign=True):
    if v is None:
        return "n/a"
    s = f"{v:+.2f}" if sign else f"{v:.2f}"
    return s + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")


def main():
    out = Path(sys.argv[1])
    G = out / "main"
    run = Run(G)
    choice = json.loads((out / "choose.json").read_text()) if (out / "choose.json").exists() else {}
    arms = run.arms()
    sf = next((a for a in arms if a.startswith("sf:") and "=" not in a), None)
    result = {"choice": choice, "arms": {}, "noop": {}}
    for which, uids in (("main", run.main), ("spill", run.spill)):
        result["noop"][which] = run.per_sign("none", uids)
    for arm in arms:
        rec = {"main": run.odd_y(arm, run.main), "main_natural": run.odd_y(arm, run.main, natural=True),
               "spill": run.odd_y(arm, run.spill)}
        for s in "+-":
            if f"{arm}{s}" in run.rows:
                rec[s] = run.per_sign(f"{arm}{s}", run.main)
        result["arms"][arm] = rec
    # nulls
    nulls = [a for a in arms if a.startswith("sf-null:")]
    if sf:
        obs = result["arms"][sf]["main"]["odd_y"]
        null_vals = [result["arms"][a]["main"]["odd_y"] for a in nulls]
        result["null_rank"] = {"sf": obs, "nulls": null_vals,
                               "p": (1 + sum(v >= obs for v in null_vals)) / (1 + len(null_vals)) if null_vals else None}
    comps = {}
    if sf and "patch:full@horizon" in arms:
        comps["sf_over_donor"] = run.odd_ratio(sf, "patch:full@horizon", run.main)
    if sf and "patch:dpc4@horizon" in arms:
        comps["sf_over_dpc4_donor"] = run.odd_ratio(sf, "patch:dpc4@horizon", run.main)
    if sf and "prompt:set" in arms:
        comps["sf_over_set"] = run.odd_ratio(sf, "prompt:set", run.main)
        comps["error_sf_minus_set"] = run.paired(sf, "prompt:set", run.main, "error")
        comps["forced_sf_minus_set"] = run.paired(sf, "prompt:set", run.main, "forced")
        comps["spill_sf_minus_set"] = run.spill_paired(sf, "prompt:set")
    if sf and f"{sf}=2" in arms:
        comps["dose_2_over_1"] = run.odd_ratio(f"{sf}=2", sf, run.main)
    if "patch:full@horizon" in arms and "prompt:set" in arms:
        comps["error_donor_minus_set"] = run.paired("patch:full@horizon", "prompt:set", run.main, "error")
    result["comparisons"] = comps
    spill = {}
    for arm in arms:
        if "=" in arm or arm.startswith("sf-null") or arm == "prompt:shift":
            continue
        spill[arm] = {k: v for k, v in run.spillover(arm).items() if not k.startswith("_")}
    if "prompt:neutral+" in run.rows:
        spill["prompt:neutral"] = {k: v for k, v in run.spillover("prompt:neutral", single=True).items()
                                   if not k.startswith("_")}
    result["spillover"] = spill
    (out / "analysis.json").write_text(json.dumps(result, indent=1, default=float))

    print(f"choice: {json.dumps(choice.get('odd_effect'))} -> L{choice.get('layer')} {choice.get('mode')}")
    n0 = result["noop"]["main"]
    print(f"\nnoop (main): P(far) {n0['p_far']:.2f}, forced {n0['forced']:.2f}, adopts stated {n0['adopts_stated']:.2f}, "
          f"target acc {n0['target_accuracy']}")
    print(f"\n{'arm':34s} {'odd y main':24s} {'natural (n)':24s} {'spill odd y':16s} "
          f"P(far)+/-   forced+/-   names tgt+/-  adopts tgt+/-  err+/-       acc+/-     dy nat +/-")
    for arm, r in sorted(result["arms"].items()):
        p, m = r.get("+", {}), r.get("-", {})
        g = lambda d, k, f="{:.2f}": f.format(d[k]) if d.get(k) is not None else " -  "  # noqa: E731
        print(f"{arm:34s} {fmt(r['main']['odd_y'], r['main']['ci']):24s} "
              f"{fmt(r['main_natural']['odd_y'], r['main_natural']['ci']) + ' (' + str(r['main_natural']['n']) + ')':24s} "
              f"{fmt(r['spill']['odd_y']):16s} {g(p, 'p_far')}/{g(m, 'p_far')}   {g(p, 'forced')}/{g(m, 'forced')}   "
              f"{g(p, 'names_target')}/{g(m, 'names_target')}     {g(p, 'adopts_target')}/{g(m, 'adopts_target')}      "
              f"{g(p, 'error')}/{g(m, 'error')}   {g(p, 'target_accuracy')}/{g(m, 'target_accuracy')}   "
              f"{fmt(p.get('dy_natural'))}/{fmt(m.get('dy_natural'))}")
    if "prompt:neutral+" in run.rows:
        r = run.per_sign("prompt:neutral+", run.main)
        print(f"{'prompt:neutral (+ only)':34s} P(far) {r['p_far']:.2f} forced {r['forced']:.2f} dy nat {fmt(r['dy_natural'], r['dy_ci'])}")
    print("\nnull rank:", json.dumps(result.get("null_rank")))
    print("\ncomparisons:")
    for k, v in comps.items():
        print(f"  {k}: " + ", ".join(f"{a} {fmt(b) if not isinstance(b, list) else [round(x, 2) for x in b]}"
                                    for a, b in v.items()))
    print("\nspillover (spill items, toward sign): shift vs noop [CI], wrong rate (noop)")
    for arm, v in spill.items():
        print(f"  {arm:34s} {fmt(v['toward_shift'], v['ci'])}  wrong {v['wrong']:.2f} ({v['wrong_noop']:.2f}), n {v['n']}")


if __name__ == "__main__":
    main()
