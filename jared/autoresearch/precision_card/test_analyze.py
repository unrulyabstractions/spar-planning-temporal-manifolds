"""analyze.py on a synthetic gencheck dir: odd y, trace horizons, spillover signs, paired differences."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import analyze  # noqa: E402


def row(uid, near_first, regime, horizon, near=("1 week", 1 / 52), far=("5 years", 5.0), pair="p"):
    return {"uid": uid, "pair_id": pair, "near_first": near_first, "regime": regime, "horizon": horizon,
            "near": {"delay": near[0], "delay_years": near[1]}, "far": {"delay": far[0], "delay_years": far[1]},
            "correct_option": "far" if regime == "both" else "near"}


def write(tmp, bank, gencheck):
    (tmp / "g/gencheck/traces").mkdir(parents=True)
    with open(tmp / "bank.jsonl", "w") as f:
        for r in bank:
            f.write(json.dumps(r) + "\n")
    for label, rows in gencheck.items():
        texts = [r.pop("_text") for r in rows]
        with open(tmp / f"g/gencheck/{label}.jsonl", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        with open(tmp / f"g/gencheck/traces/{label}.s0.jsonl", "w") as f:
            f.write("".join(json.dumps({"uid": r["uid"], "text": t}) + "\n" for r, t in zip(rows, texts)))


def gen(uid, y, far, target=None, forced=False, said="2 years"):
    return {"uid": uid, "y": y, "chose_far": far, "forced": forced, "target": target,
            "_text": f"<think>The time horizon is {said}.</think> I choose"}


def test_run_numbers_on_synthetic_rows(tmp_path):
    bank = [row("m1", True, "near_only", "2 years", pair="m"), row("m2", False, "near_only", "2 years", pair="m"),
            row("s1", True, "both", "120 years", pair="s"), row("s2", False, "both", "120 years", pair="s")]
    g = {"none": [gen("m1", -5, False), gen("m2", -3, False), gen("s1", 4, True, said="120 years"),
                  gen("s2", 2, True, said="120 years")],
         "sf+": [gen("m1", 3, True, "2 decades", said="2 decades"), gen("m2", 1, True, "2 decades", said="20 years"),
                 gen("s1", 6, True, "120 decades"), gen("s2", 6, True, "120 decades")],
         "sf-": [gen("m1", -7, False, "2 months", said="2 months"), gen("m2", -7, False, "2 months"),
                 gen("s1", 0, False, "120 months"), gen("s2", 0, True, "120 months", forced=True)],
         "set+": [gen("m1", -5, False, "2 decades"), gen("m2", -3, False, "2 decades"),
                  gen("s1", 4, True, "120 decades"), gen("s2", 2, True, "120 decades")],
         "set-": [gen("m1", -5, False, "2 months"), gen("m2", -3, False, "2 months"),
                  gen("s1", -4, False, "120 months"), gen("s2", -2, False, "120 months")]}
    write(tmp_path, bank, g)
    (tmp_path / "pairs_main.txt").write_text("m\n")
    (tmp_path / "pairs_spill.txt").write_text("s\n")
    run = analyze.Run(tmp_path / "g", tmp_path / "bank.jsonl", tmp_path)
    assert run.main == ["m1", "m2"] and run.spill == ["s1", "s2"] and run.arms() == ["set", "sf"]
    assert run.odd_y("sf", run.main)["odd_y"] == pytest.approx(((3 + 7) / 2 + (1 + 7) / 2) / 2)
    assert run.odd_y("sf", run.spill, natural=True)["n"] == 1            # s2's - trace was force-closed
    plus = run.per_sign("sf+", run.main)
    assert plus["names_target"] == 1.0 and plus["adopts_target"] == 1.0 and plus["error"] == pytest.approx(0)
    assert plus["target_accuracy"] == 1.0                                 # 20 years >= 5: far, and both chose far
    assert run.per_sign("set+", run.main)["error"] == pytest.approx(1.0)  # still says 2 years against 2 decades
    err = run.paired("sf", "set", run.main, "error", signs="+")
    assert err["diff"] == pytest.approx(-1.0)
    # spill items are "both": the toward sign is -, s * (y - y0) = -(0 - 4), -(0 - 2) for sf; set: 8, 4
    sp = run.spillover("sf")
    assert sp["toward_shift"] == pytest.approx(3.0) and sp["wrong"] == 0.5 and sp["wrong_noop"] == 0.0
    assert run.spillover("set")["toward_shift"] == pytest.approx(6.0)
    assert run.spill_paired("sf", "set")["diff"] == pytest.approx(-3.0)
    assert analyze.rational(bank[0], 0.001) is None and analyze.toward_sign(bank[2]) == -1
