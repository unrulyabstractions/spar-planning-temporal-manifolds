"""One table across eval types, next to the main run: the report card's headline numbers per type, the same numbers
for each type's 20 T0-template twins vs its 140 base and order-swap prompts, and for its prompts whose horizon is
written in years vs in another unit. Added analysis only: every number comes from report_card.py's own scoring (`Run`,
`score`), and every subset uses its `drop_pairs` mechanism (a pair's prompts share their unit in these banks).

    python evaltype_compare.py --main reports/main_20261204.json \
        --run city_values=../results/evals2/evals/city_values_unitfix --run public_health=... \
        --before city_values=../results/evals/evals/city_values --before public_health=... --out reports/evaltype_summary

Twins are the items whose pair id ends in "_twin" (prompt_bank/data/evaltype/README.md). G3 cannot be measured on these
banks (no donor prompt fits a whole-number horizon, so the patch stage is not run); its row is the main run's,
labelled as carried over.

Why the unit split: before PR #37 (evaltype-runner 98fe587), with --absolute steer_horizon.py wrote each target in
the item's own unit (a target of 10^t years became "10^t months" on a month item), and steer/items.py read the item's
horizon number as years. So on prompts whose horizon is not in years, the text rewrite, own, moveto, the crossing split
and every edit sized or signed by the prompt's own horizon (lineto, lineto_m, randtoJ, shuftoJ, randrepJ, dirto_*)
were wrong; replace, the unedited readout and shufrepJ were not. Runs on the fixed runner score every unit; the unit
split is kept as a check. --before gives a type's run from before the fix: its year-only reading (every null family
valid there) is listed next to the fixed run's, with how closely the two runs' year prompts agree on the arms the fix
recomputed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import report_card as rc

REPLACE_NULLS = ("random (replace-sized)", "shuffled curve (replace form)")    # C1's families (RULES_DRAFT.md)
MOVETO_NULLS = ("random (size-matched)", "shuffled curve")


YEAR_UNITS = ("year", "years")
SUBSETS = ("all", "base+swap", "twins", "years", "other units")


def is_twin(pair_id: str) -> bool:
    return pair_id.endswith("_twin")


def card(run_dir: Path, subset: str, B: int) -> dict:
    """The report card (as its JSON) of one run on one of SUBSETS: all prompts, the base and swap prompts, the twins,
    the prompts whose horizon is written in years, or those written in another unit."""
    items = rc.read_jsonl(Path(run_dir) / "items.jsonl")
    keep = {"all": lambda it: True, "base+swap": lambda it: not is_twin(it["pair_id"]),
            "twins": lambda it: is_twin(it["pair_id"]), "years": lambda it: it["unit"] in YEAR_UNITS,
            "other units": lambda it: it["unit"] not in YEAR_UNITS}[subset]
    drop = sorted({it["pair_id"] for it in items if not keep(it)})
    run = rc.Run(run_dir, "m1", 20, subset="all", drop_pairs=drop)
    return json.loads(rc.to_json(rc.score(run, B=B)))


def pct(s: dict | None) -> str:
    return "-" if s is None else f"{100 * s['est']:.1f} [{100 * s['lo']:.1f}, {100 * s['hi']:.1f}]"


def pts(s: dict | None) -> str:
    return "-" if s is None else f"{100 * s['est']:+.1f} [{100 * s['lo']:+.1f}, {100 * s['hi']:+.1f}]"


def logit(s: dict | None) -> str:
    return "-" if s is None else f"{s['est']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}]"


def null_cell(c: dict, arm: str, families) -> str:
    """'p / p' (one per family, '-' for a family the run does not have; 0.05 = beats all 19 draws), and the largest
    null share among the families it has."""
    rows = [c["nulls"].get(f"{arm} vs {f}") for f in families]
    if all(r is None for r in rows):
        return "-"
    return (" / ".join("-" if r is None else f"{r['p']:.2f}" for r in rows)
            + f" (max {100 * max(r['null_max'] for r in rows if r is not None):.1f})")


def row(name: str, subset: str, c: dict) -> list[str]:
    arms, diffs = c["arms"], c["diffs"]
    rep = arms.get("replace", {})
    return [name, subset, f"{c['n_prompts']} ({c['n_pairs']})", pct(rep.get("follows")), pct(arms["none"]["follows"]),
            pct(arms.get("text", {}).get("follows")), pts(diffs.get("replace - none", {}).get("follows")),
            pts(diffs.get("replace - text", {}).get("follows")), pct(rep.get("agree_text")),
            logit(rep.get("toward_logit")), null_cell(c, "replace", REPLACE_NULLS),
            null_cell(c, "moveto", MOVETO_NULLS)]


def unit_row(name: str, subset: str, c: dict) -> list[str]:
    """The arms the unit bug touched (text, moveto, own) next to those it did not (replace, none), and G1 (it reads the
    item's own l)."""
    arms, diffs, g = c["arms"], c["diffs"], c["gates"]
    follows = lambda a: pct(arms.get(a, {}).get("follows"))
    g1 = f"{100 * g['G1']['gap']:.1f} pts (n={g['G1']['n'][0]}/{g['G1']['n'][1]})" if "G1" in g else "-"
    return [name, subset, f"{c['n_prompts']} ({c['n_pairs']})", follows("replace"), follows("none"), follows("text"),
            follows("moveto"), follows("own"), pts(diffs.get("replace - text", {}).get("follows")),
            pct(arms.get("replace", {}).get("agree_text")), g1]


RECOMPUTED_ARMS = ("text", "own", "moveto")      # the arms a unit-fix rerun recomputes (evaltype/unitfix_seed.py)


def rerun_agreement(before: Path, fixed: Path) -> dict:
    """For each recomputed arm, on the year prompts (which the fix does not change): the share of (prompt, target)
    readouts with the same sign in the run before the fix and the fixed rerun, and the largest |difference| in
    logits. Shows how far the two processes (and GPUs) differ, since a rerun's card mixes their rows."""
    rows = {}
    for which, d in (("before", before), ("fixed", fixed)):
        for r in rc.read_jsonl(Path(d) / "readout.jsonl"):
            if r["exp"] == "m1" and r["arm"] in RECOMPUTED_ARMS:
                rows.setdefault(r["arm"], {}).setdefault(which, {})[round(float(r["x"]), 4)] = r["y"]
    years = [it["unit"] in YEAR_UNITS for it in rc.read_jsonl(Path(fixed) / "items.jsonl")]
    out = {}
    for arm in [a for a in RECOMPUTED_ARMS if len(rows.get(a, {})) == 2]:       # the arms both runs have
        old, new = rows[arm]["before"], rows[arm]["fixed"]
        pairs = [(old[x][i], new[x][i]) for x in sorted(set(old) & set(new)) for i in range(len(years))
                 if years[i] and old[x][i] is not None and new[x][i] is not None]
        out[arm] = {"n": len(pairs), "same_sign": sum((a > 0) == (b > 0) for a, b in pairs) / len(pairs),
                    "max_abs_diff": max(abs(a - b) for a, b in pairs)}
    return out


def gate_cells(c: dict, g3_main: dict | None) -> list[str]:
    g = c["gates"]
    ok = lambda x: "pass" if x["pass"] else "FAIL"
    g1 = (f"{100 * g['G1']['gap']:.1f} pts (n={g['G1']['n'][0]}/{g['G1']['n'][1]}) {ok(g['G1'])}"
          if "G1" in g else "MISSING")
    if "G2" in g:
        by = g["G2"]["by_arm"]
        worst = min(by[a]["agree_share"] for a in rc.G2_ARMS if a in by) if by else float("nan")
        g2 = f"{g['G2']['n_prompts']} prompts, lowest agree {100 * worst:.1f}% {ok(g['G2'])}"
    else:
        g2 = "MISSING"
    if "G3" in g:
        g3 = f"{100 * g['G3']['follows_donor']:.1f}% (n={g['G3']['n_valid']}) {ok(g['G3'])}"
    elif g3_main:
        g3 = (f"not measurable; carried over from main_20261204: {100 * g3_main['follows_donor']:.1f}% "
              f"(n={g3_main['n_valid']})")
    else:
        g3 = "MISSING"
    g4 = (f"{g['G4']['n_centroid_prompts']} centroid prompts, {g['G4']['left_out_same_text']} left out"
          if "G4" in g else "MISSING")
    return [g1, g2, g3, g4]


HEAD = ["type", "prompts", "high-return prompts (pairs)", "follows: replace", "follows: none", "follows: text",
        "replace - none (pts)", "replace - text (pts)", "replace agrees with text", "replace: logit toward target",
        "replace vs replace-sized nulls: p (rand / shuf)", "moveto vs moveto-sized nulls: p (rand / shuf)"]


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def summarize(main: dict, runs: dict[str, Path], B: int = 2000, before: dict[str, Path] | None = None) -> tuple[str, dict]:
    g3_main = main["gates"].get("G3")
    before = before or {}
    cards = {name: {s: card(d, s, B) for s in SUBSETS} for name, d in runs.items()}
    for name, d in before.items():
        cards[name]["years, before the fix"] = card(d, "years", B)
    head_rows = [row("main_20261204 (t0_eval_s1)", "all 200", main)]
    head_rows += [row(n, "all 160", c["all"]) for n, c in cards.items()]
    year_rows = [row("main_20261204 (t0_eval_s1)", "all 200 (all in years)", main)]
    year_rows += [r for n, c in cards.items() for r in
                  [row(n, "years only", c["years"])] + ([row(n, "years only, before the fix", c["years, before the fix"])]
                                                        if n in before else [])]
    rerun_section = []
    if before:
        agree = {n: rerun_agreement(d, runs[n]) for n, d in before.items()}
        rerun_section = [
            "", "## Rerun vs the run before the fix, on year prompts (the arms the rerun recomputed)", "",
            "A rerun's card mixes the earlier run's rows with the rerun's, so this is the noise that mixing adds: "
            "same sign of the readout on every (year prompt, target), and the largest \\|difference\\| in logits.", "",
            *table(["type", "arm", "(prompt, target) readouts", "same sign", "largest \\|difference\\| (logits)"],
                   [[n, a, str(v["n"]), f"{100 * v['same_sign']:.1f}%", f"{v['max_abs_diff']:.2f}"]
                    for n, ag in agree.items() for a, v in ag.items()])]
        for n, ag in agree.items():
            cards[n]["rerun agreement on year prompts"] = ag
    unit_rows = [unit_row(n, s, c[s]) for n, c in cards.items() for s in ("years", "other units")]
    split_rows = [row(n, s, c[s]) for n, c in cards.items() for s in ("base+swap", "twins")]
    gates = [["main_20261204 (t0_eval_s1)", *gate_cells(main, None)]]
    gates += [[n, *gate_cells(c["all"], g3_main)] for n, c in cards.items()]
    L = ["# Eval-type banks under the main run's protocol: summary",
         "",
         "Every number is `report_card.py`'s (`--exp m1 --layer 20 --subset all`; claims' scope: high-return prompts, "
         "r* >= 0.10; counted (prompt, target) pairs |effective l| >= 0.2; 95% pair-bootstrap intervals, B = "
         f"{B}). Shares in %, differences in points. Null cells: rank p against each of the two families (K = 19; "
         "0.05 = beats every draw), and the largest null's follows share. The main run's row is read from "
         "`reports/main_20261204.json`. Plan and deviations: `EVALTYPE_PLAN.md`.",
         "",
         "## Headline, all prompts of each bank (every unit)",
         "",
         "Every run here scores prompts in every unit with the unit-fixed runner (PR #37). "
         + (f"Reruns of runs made before the fix ({', '.join(before)}): the rows the bug could not touch (replace, "
            "none, shufrepJ, ...) are the earlier run's, and text, own and moveto were recomputed; the edits sized "
            "or signed by the prompt's own horizon (randrepJ, randtoJ, shuftoJ, lineto, lineto_m, dirto_*) were not "
            "rerun, so their random-direction and moveto null cells are '-' (their year-only values, from the run "
            "before the fix, are in the next table). " if before else "")
         + "Null cells: '-' for a family the run does not have.",
         "", *table(HEAD, head_rows),
         "",
         "## Headline, prompts whose horizon is written in years",
         "",
         "The fix changes nothing on year prompts" + (": the 'before the fix' rows are the earlier cards' clean "
                                                       "reading, with every null family." if before else "."),
         "", *table(HEAD, year_rows),
         "",
         "## Years vs other units: the arms the unit bug touched (text, moveto, own) and those it did not",
         "",
         "G1 reads each prompt's own horizon, so before the fix it was valid on year prompts only.",
         "", *table(["type", "prompts", "high-return prompts (pairs)", "follows: replace", "follows: none",
                     "follows: text", "follows: moveto", "follows: own", "replace - text (pts)",
                     "replace agrees with text", "G1 gap"], unit_rows),
         *rerun_section,
         "",
         "## Validity gates (RULES_DRAFT.md section 1)",
         "",
         "G3 needs the donor patch stage, which has nothing to patch on these banks (whole-number horizons: no donor "
         "with the recipient's token count); it is carried over from the main run and is not a result of these runs.",
         "", *table(["type", "G1 behaviour (>= 50 pts)", "G2 readout = choice (>= 60 prompts; each arm >= 95% agree, "
                     ">= 90% parse)", "G3 donor patch (>= 80%)", "G4 fitting data"], gates),
         "",
         "## Twins (T0 template, 20 prompts) vs base and order-swap prompts (140)",
         "",
         "The twins are each type's within-run positive control: the same choice rendered in the T0 template. "
         "Twins are scored as their own pairs (one prompt each). Gates are not split.",
         "", *table(HEAD, split_rows), ""]
    return "\n".join(L), cards


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--main", type=Path, required=True, help="the main run's report card JSON")
    p.add_argument("--run", action="append", required=True, metavar="TYPE=DIR", help="an eval type's run directory")
    p.add_argument("--before", action="append", default=[], metavar="TYPE=DIR",
                   help="that type's run from before the unit fix, when --run is its rerun")
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--out", type=Path, help="write <out>.md and <out>.json")
    a = p.parse_args(argv)
    runs = dict(r.split("=", 1) for r in a.run)
    before = dict(r.split("=", 1) for r in a.before)
    md, cards = summarize(json.loads(a.main.read_text()), {k: Path(v) for k, v in runs.items()}, a.B,
                          {k: Path(v) for k, v in before.items()})
    print(md)
    if a.out:
        a.out.with_suffix(".md").write_text(md)
        a.out.with_suffix(".json").write_text(json.dumps(cards, indent=1) + "\n")


if __name__ == "__main__":
    main()
