"""The pre-registered phrase push (jared/EvalsPreregPhraseSteer.md): `trend` at the horizon's last token, x = 1.0, both
signs, against K covariance-matched null directions. H1 implied (life events, confirmatory), H2 explicit numbers and H3
vague horizons (secondary, Holm over the two). Scored exactly as the spec's "Analysis (fixed now)".

  pairs  the pre-registered pairs (implied.py --pairs; default confirmatory) that are complete in an items.jsonl (both
         orders readable), one id per line, for replay_eval.py --gen-pair-ids (box_phrase_steer.sh)
  score  per hypothesis, from replay_eval's gencheck files:
           odd y = (y+ - y-)/2 per item, mean over all traces (force-closed included), for the push and each null
           1. nulls.prediction_interval_p(push odd y, the K nulls' odd y) (t, K - 1 df), and nulls.rank_p
           2. the pair bootstrap (shared_direction.pair_ci: 2000 resamples, pairs resampled) of the per-item
              push - mean of the K nulls, lower bound > 0
           pass: H1 if p < 0.05 and 2. holds; H2 and H3 if their Holm-adjusted p (over both; an unrun one counts as
           p = 1) < 0.05 and 2. holds. An incomplete hypothesis is "not run", never "failed".
         Reported beside it: odd y on natural traces (not force-closed in either sign nor in the noop), the damage check
         (per sign, y - noop y on items natural in both, and the forced rate), and H1 - H2 paired by item.
         Writes --out (json) and prints a markdown table.

Every statistic is over the items every arm scored (an item whose trace has no y in some arm is dropped from all, and
counted in "dropped").

Usage: phrase_steer.py pairs ITEMS.jsonl --t0-bank DIR --nh-bank DIR [--pairs confirmatory|offset0|FILE]
       phrase_steer.py score H1=DIR [H2=DIR] [H3=DIR] --out FILE [--push trend] [--nulls covariance[0] ...]
Run with PYTHONPATH=evaluation:steering:prompt_bank (nulls.py; implied.py's patching for `pairs`).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import nulls
from shared_direction import odd_y, pair_ci

ALPHA = 0.05
SPAN = "horizon_last"
PUSH = "trend"
NULLS = [f"covariance[{i}]" for i in range(9)]           # K = 9
CONDITIONS = {"H1": "implied", "H2": "explicit", "H3": "vague"}
SECONDARY = ("H2", "H3")


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p)]


# ------------------------------------------------------------------ pairs

def complete_pairs(items: list[dict], wanted: list[str]) -> list[str]:
    """The pairs of `wanted` (in its order) with both orders among the verification items."""
    count = Counter(it["pair_id"] for it in items if it["split"] == "verification")
    return [p for p in wanted if count[p] == 2]


def cmd_pairs(a) -> None:
    import implied                                          # needs patching (evaluation/) on the path
    wanted = implied.select_pairs(a.pairs, read_jsonl(Path(a.t0_bank) / "prompts.jsonl"), Path(a.nh_bank))
    keep = complete_pairs(read_jsonl(Path(a.items)), wanted)
    print(f"pairs: {len(keep)} of {len(wanted)} complete in {a.items}", file=sys.stderr)
    print("\n".join(keep))


# ------------------------------------------------------------------ score

def mean_ci(values: dict) -> dict:
    """Mean and 95% pair-bootstrap CI of {uid: value}; None when empty."""
    if not values:
        return {"mean": None, "ci": None, "n": 0}
    lo, hi = pair_ci(values)
    return {"mean": float(np.mean(list(values.values()))), "ci": [float(lo), float(hi)], "n": len(values)}


def arm_rows(gencheck: Path, name: str) -> dict:
    """{uid: row} of one gencheck file (name: "none" or a signed arm label)."""
    return {r["uid"]: r for r in read_jsonl(gencheck / f"{name}.jsonl")}


def missing_files(out_dir: Path, labels: list[str]) -> list[str]:
    names = ["none"] + [f"{label}{sign}" for label in labels for sign in "+-"]
    return [n for n in names if not (out_dir / "gencheck" / f"{n}.jsonl").exists()]


def hypothesis(out_dir: Path, push: str, null_labels: list[str]) -> dict:
    """Every statistic of one hypothesis (one condition's gencheck directory), or {"status": "not run", ...}."""
    missing = missing_files(out_dir, [push] + null_labels)
    if missing:
        return {"status": "not run", "dir": str(out_dir), "missing": missing}
    gc = out_dir / "gencheck"
    push_odd = odd_y(out_dir, push)
    null_odd = [odd_y(out_dir, n) for n in null_labels]
    scored = set(push_odd).intersection(*null_odd)
    every = set(push_odd).union(*null_odd)
    uids = sorted(scored)
    push_mean = float(np.mean([push_odd[u] for u in uids]))
    null_means = [float(np.mean([n[u] for u in uids])) for n in null_odd]
    diff = {u: push_odd[u] - float(np.mean([n[u] for n in null_odd])) for u in uids}

    noop = arm_rows(gc, "none")
    signed = {label: {s: arm_rows(gc, f"{label}{s}") for s in "+-"} for label in [push] + null_labels}

    def natural(label: str) -> list[str]:
        """Items whose traces closed on their own in both signs of the arm and in the noop."""
        return [u for u in uids if not (noop[u]["forced"] or signed[label]["+"][u]["forced"]
                                        or signed[label]["-"][u]["forced"])]

    push_natural = mean_ci({u: push_odd[u] for u in natural(push)})
    null_natural = [float(np.mean([n[u] for u in natural(label)])) if natural(label) else None
                    for n, label in zip(null_odd, null_labels)]
    known = [v for v in null_natural if v is not None]
    damage = {}
    for s in "+-":
        rows = signed[push][s]
        both = [u for u in uids if rows[u]["y"] is not None and noop[u]["y"] is not None
                and not rows[u]["forced"] and not noop[u]["forced"]]
        damage[s] = {"dy_vs_noop": mean_ci({u: rows[u]["y"] - noop[u]["y"] for u in both}),
                     "forced_rate": float(np.mean([rows[u]["forced"] for u in uids])),
                     "p_far": float(np.mean([bool(rows[u]["chose_far"]) for u in uids]))}
    lo, hi = pair_ci(diff)
    return {
        "status": "run", "dir": str(out_dir), "n_items": len(uids), "n_pairs": len({u.split("-")[0] for u in uids}),
        "dropped": sorted(every - scored),
        "push": {"label": push, **mean_ci({u: push_odd[u] for u in uids})},
        "nulls": {"labels": null_labels, "odd_y": null_means, "mean": float(np.mean(null_means))},
        "p_prediction_interval": nulls.prediction_interval_p(push_mean, np.array(null_means)),
        "p_rank": nulls.rank_p(push_mean, np.array(null_means)),
        "push_minus_mean_null": {"mean": float(np.mean(list(diff.values()))), "ci": [float(lo), float(hi)],
                                 "n": len(diff)},
        "natural": {"push": push_natural, "nulls_mean": float(np.mean(known)) if known else None,
                    "nulls_n": [len(natural(label)) for label in null_labels]},
        "damage": damage,
        "noop": {"forced_rate": float(np.mean([noop[u]["forced"] for u in uids])),
                 "p_far": float(np.mean([bool(noop[u]["chose_far"]) for u in uids]))},
        "per_item_push_minus_mean_null": diff,
    }


def decide(results: dict) -> None:
    """Adds "p_used" and "pass" to every run hypothesis: H1 at ALPHA alone, H2 and H3 Holm-adjusted over both (an unrun
    one counts as p = 1, so the family stays two tests)."""
    if results.get("H1", {}).get("status") == "run":
        r = results["H1"]
        r["p_used"] = r["p_prediction_interval"]
    p = [results[h]["p_prediction_interval"] if results.get(h, {}).get("status") == "run" else 1.0 for h in SECONDARY]
    for h, adjusted in zip(SECONDARY, nulls.holm(p)):
        if results.get(h, {}).get("status") == "run":
            results[h]["p_used"] = float(adjusted)
    for r in results.values():
        if r.get("status") == "run":
            r["pass"] = bool(r["p_used"] < ALPHA and r["push_minus_mean_null"]["ci"][0] > 0)


def contrast(results: dict) -> dict | None:
    """H1 - H2 per item (the same T0 uid in both banks), paired by scenario: reported, not tested."""
    if not all(results.get(h, {}).get("status") == "run" for h in ("H1", "H2")):
        return None
    d1, d2 = (results[h]["per_item_push_minus_mean_null"] for h in ("H1", "H2"))
    return mean_ci({u: d1[u] - d2[u] for u in sorted(set(d1) & set(d2))})


def fmt(v, ci=None, signed=True) -> str:
    if v is None:
        return "—"
    s = f"{v:+.2f}" if signed else f"{v:.2f}"
    return s + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")


def table(results: dict, h1_h2) -> str:
    head = ("| hypothesis | items (pairs) | push odd y | nulls' mean odd y | PI p (used) | rank p | push − mean null | "
            "pass | natural: push (n) / nulls' mean | dy vs noop, natural: + / − | forced + / − / noop |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for h, cond in CONDITIONS.items():
        r = results.get(h, {"status": "not run"})
        if r["status"] != "run":
            lines.append(f"| {h} {cond} | not run | | | | | | not run | | | |")
            continue
        d = r["damage"]
        lines.append(
            f"| {h} {cond} | {r['n_items']} ({r['n_pairs']}) | {fmt(r['push']['mean'], r['push']['ci'])} | "
            f"{fmt(r['nulls']['mean'])} | {r['p_prediction_interval']:.3f} ({r['p_used']:.3f}) | {r['p_rank']:.2f} | "
            f"{fmt(r['push_minus_mean_null']['mean'], r['push_minus_mean_null']['ci'])} | "
            f"{'PASS' if r['pass'] else 'fail'} | {fmt(r['natural']['push']['mean'], r['natural']['push']['ci'])} "
            f"({r['natural']['push']['n']}) / {fmt(r['natural']['nulls_mean'])} | "
            f"{fmt(d['+']['dy_vs_noop']['mean'], d['+']['dy_vs_noop']['ci'])} ({d['+']['dy_vs_noop']['n']}) / "
            f"{fmt(d['-']['dy_vs_noop']['mean'], d['-']['dy_vs_noop']['ci'])} ({d['-']['dy_vs_noop']['n']}) | "
            f"{d['+']['forced_rate']:.2f} / {d['-']['forced_rate']:.2f} / {r['noop']['forced_rate']:.2f} |")
    if h1_h2:
        lines.append(f"\nH1 − H2 (push − mean null), paired by item: {fmt(h1_h2['mean'], h1_h2['ci'])}, "
                     f"{h1_h2['n']} items")
    for h in CONDITIONS:
        r = results.get(h, {})
        if r.get("status") == "run":
            lines.append(f"{h} nulls' odd y: " + ", ".join(f"{v:+.2f}" for v in r["nulls"]["odd_y"])
                         + (f"; dropped {r['dropped']}" if r["dropped"] else ""))
        elif r.get("missing"):
            lines.append(f"{h} not run: missing {len(r['missing'])} gencheck files ({', '.join(r['missing'][:4])} ...)")
    return "\n".join(lines)


def cmd_score(a) -> None:
    push = f"{a.push}@{a.span}"
    null_labels = [f"{n}@{a.span}" for n in a.nulls]
    if len(null_labels) < 2:
        sys.exit("score: at least 2 nulls (the prediction interval needs a spread)")
    results = {}
    for entry in a.runs:
        h, _, out_dir = entry.partition("=")
        if h not in CONDITIONS:
            sys.exit(f"score: {h!r} is not one of {list(CONDITIONS)}")
        results[h] = hypothesis(Path(out_dir), push, null_labels)
    decide(results)
    h1_h2 = contrast(results)
    md = table(results, h1_h2)
    Path(a.out).write_text(json.dumps({"push": push, "nulls": null_labels, "alpha": ALPHA, "results": results,
                                       "h1_minus_h2": h1_h2, "table": md}, indent=1))
    print(md)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("pairs")
    pr.add_argument("items")
    pr.add_argument("--t0-bank", required=True)
    pr.add_argument("--nh-bank", required=True)
    pr.add_argument("--pairs", default="confirmatory", help="implied.py --pairs: confirmatory, offset0 or a file")
    sc = sub.add_parser("score")
    sc.add_argument("runs", nargs="+", help="H1=DIR H2=DIR H3=DIR: replay_eval --out directories")
    sc.add_argument("--out", required=True)
    sc.add_argument("--push", default=PUSH)
    sc.add_argument("--nulls", nargs="+", default=NULLS)
    sc.add_argument("--span", default=SPAN)
    a = p.parse_args(argv)
    {"pairs": cmd_pairs, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
