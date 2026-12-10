"""layer_rule.py: a synthetic patch run with known layers, and Gemma 4 31B's t0_s0 run (Alan's gpu_nothink, skipped
unless ../fetch_alan_data.sh has been run), where the rules must give the main run's layers 20 and 13."""

import json
from pathlib import Path

import numpy as np
import pytest

import layer_rule

ALAN = Path(__file__).resolve().parents[1] / "data" / "alan" / "gpu_nothink"


def write_run(d: Path, follow: dict, n_pairs: int = 20) -> None:
    """Pairs straddling the boundary (one far-reading prompt and one near-reading prompt per pair, mirror donors
    reading the other way); follow[(where, layer)] = how many of the selection half's 20 items follow the donor."""
    items, y0 = [], []
    for p in range(n_pairs):
        for side in (1, -1):
            items.append({"uid": f"v{p:03d}{side}", "pair_id": f"v{p:03d}", "near_first": side > 0, "regime": "both",
                          "rstar": 0.2, "l": 0.3 * side, "d_far": 10.0, "selection_half": p % 2 == 1})
            y0.append(3.0 * side)
    y0 = np.array(y0)
    sel = np.flatnonzero([it["selection_half"] for it in items])
    rows = [{"exp": "0", "arm": "unsteered", "layer": None, "x": 0.0, "where": "", "y": y0.tolist()},
            {"exp": "0", "arm": "donor_prompt:mirror", "layer": None, "x": 0.0, "where": "", "y": (-y0).tolist()}]
    for (where, layer), k in follow.items():
        y = y0.copy()
        y[sel[:k]] *= -1                       # these selection-half items take the donor's side
        rows.append({"exp": "3", "arm": "mirror", "layer": layer, "x": 1.0, "where": where, "y": y.tolist()})
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    (d / "readout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_rules_on_a_synthetic_profile(tmp_path):
    every = {1: 20, 2: 20, 3: 19, 4: 19, 5: 19, 6: 18, 7: 10, 8: 2}          # >= 95% (19 of 20) at layers 1-5
    last = {1: 0, 4: 3, 6: 15, 8: 15}                                       # tie at 6 and 8: the smaller
    write_run(tmp_path, {**{("all", k): v for k, v in every.items()}, **{("last", k): v for k, v in last.items()}})
    r = layer_rule.choose(tmp_path)
    print(r)
    assert r["site_layer"] == 6 and r["site_last_token_share"] == 0.75
    assert r["g3_layers_at_or_above"] == [1, 2, 3, 4, 5] and r["g3_layer"] == 3
    assert r["n_selection_items"] == 20
    assert r["G1"]["gap"] == 1.0 and r["G1"]["pass"]


def test_g3_falls_back_to_95_percent_of_the_best(tmp_path):
    write_run(tmp_path, {("all", 1): 16, ("all", 2): 18, ("all", 3): 18, ("all", 4): 10, ("last", 2): 5})
    r = layer_rule.choose(tmp_path)
    assert r["g3_layers_at_or_above"] == [2, 3] and r["g3_layer"] == 2


@pytest.mark.skipif(not ALAN.exists(), reason="data/alan/ not fetched (../fetch_alan_data.sh)")
def test_gemma_t0_s0_run_gives_the_main_runs_layers():
    r = layer_rule.choose(ALAN)
    assert r["site_layer"] == 20 and r["g3_layer"] == 13
    # the all-token profile is the runner's own selection profile (steer_horizon.py, meta.json exp3), except where
    # partial patches (x = 0.25 .. 0.75) were run (layers 1 and 2, earlier choices): a later process read the
    # profile with those rows in readout.jsonl, and the runner's lookup does not filter on x, so it took x = 0.75
    rows = [json.loads(line) for line in open(ALAN / "readout.jsonl")]
    partial = {q["layer"] for q in rows if q["exp"] == "3" and q["arm"] == "mirror" and q["where"] == "all" and q["x"] != 1.0}
    runner = json.loads((ALAN / "meta.json").read_text())["exp3"]["selection_profile"]
    assert {int(k): v for k, v in runner.items() if int(k) not in partial} == \
        pytest.approx({k: v for k, v in r["all_token_profile"].items() if k not in partial})
