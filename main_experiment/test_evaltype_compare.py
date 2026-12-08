"""Tests for evaltype_compare.py on a synthetic eval-type run: base items in both option orders, and twins (one
prompt each) on which `replace` fails, so the twin rows must differ from the base+swap rows in a known way."""

import json

import numpy as np

import evaltype_compare as ec
import report_card as rc

TARGETS = [round(-0.2 + 0.1 * k, 4) for k in range(25)]


def make_evaltype_run(tmp_path, n_items=12, n_twins=6, n_nulls=3, n_month_items=4):
    """The last n_month_items base items (both orders) state their horizon in months, the rest and the twins in
    years."""
    items = []
    for k in range(n_items):
        unit = "months" if k >= n_items - n_month_items else "years"
        for nf in (True, False):
            items.append({"pair_id": f"bank_{k:03d}", "near_first": nf, "regime": "near_only", "rstar": 0.2,
                          "l": 0.3 if k % 2 else -0.3, "d_far": 10.0, "unit": unit})
    for k in range(n_twins):
        items.append({"pair_id": f"bank_{k:03d}_twin", "near_first": True, "regime": "near_only", "rstar": 0.2,
                      "l": 0.3 if k % 2 else -0.3, "d_far": 10.0, "unit": "year"})
    twin = np.array([it["pair_id"].endswith("_twin") for it in items])
    eff = np.array(TARGETS)[:, None] - 1.0
    follow = np.where(eff > 0, 4.0, -4.0) * np.ones((1, len(items)))
    rng = np.random.default_rng(0)
    arms = {"text": follow, "replace": np.where(twin[None, :], -follow, follow), "moveto": follow}
    for j in range(n_nulls):
        for fam in ("randrep", "shufrep", "randto", "shufto"):
            arms[f"{fam}{j}"] = rng.choice([-4.0, 4.0], size=follow.shape)
    rows = [{"exp": "0", "arm": "unsteered", "layer": None, "where": "", "x": 0.0,
             "y": [3.0 if it["l"] > 0 else -3.0 for it in items]}]
    for name, Y in arms.items():
        layer = None if name == "text" else 20
        rows += [{"exp": "m1", "arm": name, "layer": layer, "where": "" if layer is None else "last", "x": t,
                  "y": [float(v) for v in y]} for t, y in zip(TARGETS, Y)]
    d = tmp_path / "bank"
    d.mkdir()
    (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (d / "readout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_subsets_split_twins_from_base_and_swaps(tmp_path):
    d = make_evaltype_run(tmp_path)
    full, base, twins = (ec.card(d, s, B=50) for s in ("all", "base+swap", "twins"))
    assert (full["n_prompts"], base["n_prompts"], twins["n_prompts"]) == (30, 24, 6)
    assert (base["n_pairs"], twins["n_pairs"]) == (12, 6)
    assert base["arms"]["replace"]["follows"]["est"] == 1.0
    assert twins["arms"]["replace"]["follows"]["est"] == 0.0
    assert twins["arms"]["text"]["follows"]["est"] == 1.0
    # the whole-bank card is report_card's own, unchanged
    direct = rc.score(rc.Run(d, "m1", 20, subset="all"), B=50)
    assert full["arms"]["replace"]["follows"]["est"] == direct["arms"]["replace"]["follows"].est == 0.8


def test_unit_subsets_split_years_from_other_units(tmp_path):
    d = make_evaltype_run(tmp_path)
    years, other = ec.card(d, "years", B=50), ec.card(d, "other units", B=50)
    # 8 base items x 2 orders + 6 twins ("year" counts as years); 4 month items x 2 orders
    assert (years["n_prompts"], other["n_prompts"]) == (22, 8)
    assert (years["n_pairs"], other["n_pairs"]) == (14, 4)
    assert other["arms"]["replace"]["follows"]["est"] == 1.0           # month items are all base items


def test_summary_carries_g3_over_and_lists_every_row(tmp_path):
    d = make_evaltype_run(tmp_path)
    main = ec.card(d, "all", B=50)          # stands in for main_20261204.json
    main["gates"]["G3"] = {"layer": 13, "follows_donor": 1.0, "n_valid": 114, "pass": True}
    md, cards = ec.summarize(main, {"toy": d}, B=50)
    assert "not measurable; carried over from main_20261204: 100.0% (n=114)" in md
    assert "| toy | twins | 6 (6) | 0.0 [0.0, 0.0] |" in md
    assert "| toy | base+swap | 24 (12) | 100.0 [100.0, 100.0] |" in md
    assert set(cards["toy"]) == {"all", "base+swap", "twins", "years", "other units"}
    assert "| toy | years only | 22 (14) |" in md and "| toy | other units | 8 (4) |" in md
    # replace beats its 3 replace-sized draws of each family: p at the floor 1 / (K + 1)
    assert "0.25 / 0.25" in md
