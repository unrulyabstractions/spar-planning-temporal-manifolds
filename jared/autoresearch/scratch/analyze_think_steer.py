"""Tables for REPORT_2026-11-30 and _30b (boxes th and t2, thinking-on steering, SPEC_think_steer*.md).

For every gencheck dir given and every +x / -x arm in it: the odd part of y (`meaning`, with a 1000-resample
pair-bootstrap 95% CI) on all traces and on natural (not force-closed) traces, the generated P(far), the
force-close rate, how often the reasoning names the source horizon (`names_source`), and per sign the paired y
shift against the noop on items natural in both (`dy_natural`, item-bootstrap CI): a push that moves y the same
way at both signs is damage, not a direction.

Run from evaluation/ (defaults: box th's dirs):
  PYTHONPATH=.:../steering:../prompt_bank ~/miniconda3/envs/mp/bin/python -W ignore \
      ../jared/autoresearch/scratch/analyze_think_steer.py [root dir...]
"""
import json
import sys
from pathlib import Path

import numpy as np

import analyze
import replay_eval as rv

ROOT_TH = Path("/home/Jared/SPAR/results/th/think")
DIRS_TH = ["on/L16_k4_o0", "on/L16_k4_o1", "on/L16_k8_o0", "on/L16_k8_o1", "tw/L16_k4",
        "on/L8_k4_o0", "on/L24_k4_o0", "on/L32_k4_o0"]


def rate(rows, key):
    return float(np.mean([bool(r.get(key)) for r in rows]))


def paired_natural_shift(noop_rows, arm_rows, B=2000, seed=0):
    """Mean y(arm) - y(noop) over items natural in both, with a 95% item-bootstrap interval; None under 5 items."""
    noop = {r["uid"]: r for r in noop_rows}
    dy = np.array([r["y"] - noop[r["uid"]]["y"] for r in arm_rows
                   if r["uid"] in noop and not r["forced"] and not noop[r["uid"]]["forced"]])
    if len(dy) < 5:
        return {"n": len(dy), "dy": None, "ci": None}
    rng = np.random.default_rng(seed)
    boots = [dy[rng.integers(0, len(dy), len(dy))].mean() for _ in range(B)]
    return {"n": len(dy), "dy": float(dy.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def describe(out: Path) -> dict:
    items = rv.load_items(out, "verification")
    every_res = analyze.gencheck_results(out, items, boot=1000)
    natural_res = analyze.gencheck_results(out, items, boot=1000, natural_only=True)
    every, natural = every_res["arms"], natural_res["arms"]
    # an unparsed trace (no "I choose:" even after the force-close) has no y; gencheck_results drops it too
    rows = {f.stem: [r for r in analyze.read_jsonl(f) if r["y"] is not None]
            for f in (out / "gencheck").glob("*.jsonl")}
    table = {"none": {"p_far": rate(rows["none"], "chose_far"), "forced": rate(rows["none"], "forced"),
                      "names_source": rate(rows["none"], "names_source")}}
    for arm, r in every.items():
        plus, minus = rows[f"{arm}+"], rows[f"{arm}-"]
        nat = natural[arm]
        table[arm] = {
            "n": r["n_items"], "meaning": r["meaning"], "ci": r.get("ci", {}).get("meaning"),   # nulls: no CI
            "n_natural": nat["n_items"], "meaning_natural": nat.get("meaning"),
            "ci_natural": nat.get("ci", {}).get("meaning"),
            "p_far": [rate(plus, "chose_far"), rate(minus, "chose_far")],
            "forced": [rate(plus, "forced"), rate(minus, "forced")],
            "names_source": [rate(plus, "names_source"), rate(minus, "names_source")],
            "mean_y": [float(np.mean([q["y"] for q in plus])), float(np.mean([q["y"] for q in minus]))],
            "dy_natural": [paired_natural_shift(rows["none"], plus), paired_natural_shift(rows["none"], minus)],
        }
    # each real arm against its nulls (gencheck_results.comparisons): stat, null |95%|, rank p, K
    table["_vs_nulls"] = {"all": every_res["comparisons"], "natural": natural_res["comparisons"]}
    return table


def fmt_ci(m, ci):
    if m is None:
        return "n/a"
    return f"{m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else f"{m:+.2f}"


def main():
    root, dirs = (Path(sys.argv[1]), sys.argv[2:]) if len(sys.argv) > 1 else (ROOT_TH, DIRS_TH)
    result = {d: describe(root / d) for d in dirs}
    (root / "analysis.json").write_text(json.dumps(result, indent=1))
    for d, table in result.items():
        n0 = table["none"]
        print(f"\n## {d}   noop: P(far) {n0['p_far']:.2f}, forced {n0['forced']:.2f}")
        print(f"{'arm':38s} {'odd y, all (n)':28s} {'odd y, natural (n)':28s} {'P(far) +/-':12s} {'forced +/-':12s} "
              f"{'names_src +/-':14s} natural dy vs noop: + | -")
        for arm, r in table.items():
            if arm in ("none", "_vs_nulls"):
                continue
            all_traces = f"{fmt_ci(r['meaning'], r['ci'])} ({r['n']})"
            natural = f"{fmt_ci(r['meaning_natural'], r['ci_natural'])} ({r['n_natural']})"
            print(f"{arm:38s} {all_traces:28s} {natural:28s} "
                  f"{r['p_far'][0]:.2f}/{r['p_far'][1]:.2f}    {r['forced'][0]:.2f}/{r['forced'][1]:.2f}    "
                  f"{r['names_source'][0]:.2f}/{r['names_source'][1]:.2f}      "
                  f"{fmt_ci(r['dy_natural'][0]['dy'], r['dy_natural'][0]['ci'])} ({r['dy_natural'][0]['n']}) | "
                  f"{fmt_ci(r['dy_natural'][1]['dy'], r['dy_natural'][1]['ci'])} ({r['dy_natural'][1]['n']})")

        for which, comps in table["_vs_nulls"].items():
            for arm, by_null in comps.items():
                for null, c in by_null.items():
                    m = c.get("meaning")
                    if m:
                        print(f"  vs nulls ({which}) {arm} vs {null}: odd y {m['stat']:+.2f}, null |95%| "
                              f"{m['null_p95_abs']:.2f}, p {m['p']:.2f} (K {m['K']})")


if __name__ == "__main__":
    main()
