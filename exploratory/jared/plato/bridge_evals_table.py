"""The eval-type bridge's table (BridgeEvalsSpec.md §7): each type's bridge_result.json next to the forward run's, and
the same follow shares split by prompt variant (eval-type base and order swap vs the T0-template twins) and by the
horizon's unit. Analysis only: it reads the run directories, on the card's own bootstrap draws.

    python -m plato.bridge_evals_table --forward ~/SPAR/results/bridge/bridge/bridge_result.json \
        --runs ~/SPAR/results/platoev/bridge_evals [--out table.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from plato.bridge import BRIDGE_NULLS, REPO, report_card

TYPES = ("city_values", "public_health", "coding_agent", "role_fund_manager")
EVALTYPE = REPO / "experiments" / "prompt_bank" / "data" / "evaltype"


def pct(s) -> str:
    return f"{100 * s['est']:.1f}% [{100 * s['lo']:.1f}, {100 * s['hi']:.1f}]"


def pts(s) -> str:
    return f"{100 * s['est']:+.1f} [{100 * s['lo']:+.1f}, {100 * s['hi']:+.1f}]"


def num(s) -> str:
    return f"{s['est']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]"


def verdict(arm: dict) -> str:
    return {True: "pass", False: "fail", None: "undecided"}[arm.get("transfers")]


def main_row(name: str, r: dict, tag: str = "q8") -> str:
    """One row of the main table. Gemma's own replace minus unedited is read from the run's card (the same draws)."""
    if "not_run" in r:
        return f"| {name} | not run: {r['not_run']} |" + " |" * 9
    a = r["arms"][f"replace_{tag}"]
    null_max = " / ".join(f"{100 * a['nulls'][f]['null_max']:.1f}%" for f in BRIDGE_NULLS)
    k = min(a["nulls"][f]["K"] for f in BRIDGE_NULLS)
    ref = r["reference"]
    valid = "yes" if r["validity"]["all_hold"] else "NO"
    card = json.loads((Path(r["run_local"]) / f"card_{r['exp']}_{tag}_L{r['layer']}.json").read_text())
    own = card["diffs"]["replace - none"]["follows"]
    return (f"| {name} | {pct(a['follows'])} | {pts(a['minus_unedited'])} | {num(a['transfer_share'])} "
            f"({a['transfer_strength']}) | {pct(ref['replace'])} | {pts(own)} | {100 * ref['none']['est']:.1f}% "
            f"| {null_max} | {k} | **{verdict(a)}** | {valid} |")


def subset_stats(run_dir: Path, bank: Path, tag: str = "q8", exp: str = "pk", layer: int = 20, B: int = 2000):
    """Follow shares of replace_<tag>, Gemma's replace, unedited, text and moveto on subsets of the counted pairs,
    and the transfer share, on the card's bootstrap draws (seed 0, margin 0.2)."""
    run = report_card.Run(run_dir, exp, layer, subset="all")
    variant = {r["uid"]: r["notes"]["variant"] for r in report_card.read_jsonl(bank / "prompts.jsonl")}
    var = np.array([variant[it["uid"]] for it in run.items])
    years = np.array([it["unit"] in ("year", "years") for it in run.items])
    S = report_card.Scorer(run, B, 0, 0.2)
    groups = {"all": np.ones(run.N, bool), "base + swap": var != "twin", "twin (T0 template)": var == "twin",
              "unit years": years, "unit not years": ~years}
    out = {}
    for g, mask in groups.items():
        keep = run.keep & mask
        ts = report_card.common(run, f"replace_{tag}", "replace")
        f = {arm: S.follows(arm, ts, keep) for arm in (f"replace_{tag}", "replace", "none", "text", "moveto",
                                                       f"moveto_{tag}")}
        with np.errstate(invalid="ignore", divide="ignore"):
            share = (f[f"replace_{tag}"] - f["none"]) / (f["replace"] - f["none"])
        out[g] = {"n_prompts": int(keep.sum()), "n_pairs": S.n_counted("replace", ts, keep),
                  **{arm: report_card.Stat.of(v).__dict__ for arm, v in f.items()},
                  "transfer_share": report_card.Stat.of(share).__dict__}
    return out


def direction_stats(run_dir: Path, tag: str = "q8", exp: str = "pk", layer: int = 20, B: int = 2000) -> dict:
    """Follow shares on the counted pairs whose target makes the far option fit (target > log10 far delay: the answer
    should be far) and on those where it misses (should be near), and their mean (balanced). An edit that only pushes
    toward one option scores high on the pooled share when one side dominates the counted pairs; the balanced share
    does not reward that. Uses only target and far delay, not the item's l (BridgeEvalsSpec.md §8)."""
    run = report_card.Run(run_dir, exp, layer, subset="all")
    S = report_card.Scorer(run, B, 0, 0.2)
    ts = report_card.common(run, f"replace_{tag}", "replace")
    far = S.eff(ts) > 0
    nulls = {fam: run.nulls(pat) for fam, pat in BRIDGE_NULLS.items()}
    out = {"n_pairs_far_fits": int(S.counted(ts, None, run.Y("replace", ts))[far].sum()),
           "n_pairs_far_misses": int(S.counted(ts, None, run.Y("replace", ts))[~far].sum())}

    def sides(arm):
        f, n = S.follows(arm, ts, extra=far), S.follows(arm, ts, extra=~far)
        return f, n, (f + n) / 2

    for arm in (f"replace_{tag}", "replace", "none"):
        f, n, bal = sides(arm)
        out[arm] = {"far_fits": report_card.Stat.of(f).__dict__, "far_misses": report_card.Stat.of(n).__dict__,
                    "balanced": report_card.Stat.of(bal).__dict__}
    for fam, names in nulls.items():
        bal = np.array([sides(n)[2][0] for n in names])
        out[f"null max balanced ({fam})"] = float(bal.max()) if len(bal) else None
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forward", type=Path, required=True, help="the forward run's bridge_result.json")
    p.add_argument("--runs", type=Path, required=True, help="the eval-type run's directory (one folder per type)")
    p.add_argument("--out", type=Path)
    p.add_argument("--B", type=int, default=2000)
    a = p.parse_args(argv)

    forward = {**json.loads(a.forward.read_text()), "run_local": a.forward.parent / "gemma"}
    lines = ["| items | `replace_q8` follows | minus unedited (pts) | transfer share | Gemma `replace` "
             "| Gemma `replace` minus unedited (pts) | unedited | null max (map / key) | K | §5 | §6 valid |",
             "|---|---|---|---|---|---|---|---|---|---|---|", main_row("T0 (`t0_eval_s1`, forward run)", forward)]
    splits = ["", "| type | subset | prompts | pairs | `replace_q8` | Gemma `replace` | unedited | transfer share "
              "| text rewrite | Gemma `moveto` | `moveto_q8` |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    extra = {}
    direction = ["", "| type | pairs (far fits / misses) | `replace_q8` far fits / misses | balanced | Gemma `replace` "
                 "far fits / misses | balanced | unedited far fits / misses | null max balanced (map / key) |",
                 "|---|---|---|---|---|---|---|---|"]
    def direction_row(name, d):
        fn = lambda arm: f"{100 * d[arm]['far_fits']['est']:.1f}% / {100 * d[arm]['far_misses']['est']:.1f}%"
        return (f"| {name} | {d['n_pairs_far_fits']} / {d['n_pairs_far_misses']} | {fn('replace_q8')} "
                f"| {pct(d['replace_q8']['balanced'])} | {fn('replace')} | {pct(d['replace']['balanced'])} "
                f"| {fn('none')} | " + " / ".join(f"{100 * d[f'null max balanced ({f})']:.1f}%" for f in BRIDGE_NULLS)
                + " |")

    extra["t0_forward"] = {"direction": direction_stats(forward["run_local"], B=a.B)}
    direction.append(direction_row("T0 (forward run)", extra["t0_forward"]["direction"]))
    for t in TYPES:
        result_path = a.runs / t / "bridge_result.json"
        if not result_path.exists():
            lines.append(f"| {t} | no result |" + " |" * 9)
            continue
        r = {**json.loads(result_path.read_text()), "run_local": a.runs / t}
        lines.append(main_row(t, r))
        if "not_run" in r:
            continue
        stats = subset_stats(a.runs / t, EVALTYPE / t, B=a.B)
        d = direction_stats(a.runs / t, B=a.B)
        extra[t] = {"subsets": stats, "direction": d}
        direction.append(direction_row(t, d))
        for g, s in stats.items():
            splits.append(f"| {t} | {g} | {s['n_prompts']} | {s['n_pairs']} | {pct(s['replace_q8'])} "
                          f"| {pct(s['replace'])} | {pct(s['none'])} | {num(s['transfer_share'])} | {pct(s['text'])} "
                          f"| {pct(s['moveto'])} | {pct(s['moveto_q8'])} |")
    text = "\n".join(lines + splits + direction) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text)
        a.out.with_suffix(".json").write_text(json.dumps(extra, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
