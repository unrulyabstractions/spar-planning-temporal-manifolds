"""Tests for the inference additions (jared/EvalsInferenceSpec.md): Holm, the primary test, cells, the strength
bootstrap, the calibration items file, and the transfer report's twins, primary tests and forest plot."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering"))      # replay_eval imports patching -> steer
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prompt_bank"))   # pbank, when not installed
import analyze  # noqa: E402
import nulls  # noqa: E402
import replay_eval as rv  # noqa: E402
import transfer_eval as te  # noqa: E402
from test_transfer_eval import K, row, write_bank, write_out  # noqa: E402


# ------------------------------------------------------------------ Holm and the primary test

def test_holm_matches_hand_computation():
    # sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> running max 0.06
    assert nulls.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert nulls.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])            # capped at 1
    assert nulls.holm([0.02]) == pytest.approx([0.02])                    # m = 1: unchanged


def comp(stat, p, K, p95):
    return {"meaning": {"stat": stat, "p": p, "K": K, "null_p95_abs": p95}}


def test_strictest_test_picks_the_widest_null_not_the_best_p():
    t = analyze.strictest_test({"isotropic": comp(1.0, 0.01, 99, 0.2), "covariance": comp(1.0, 0.30, 99, 1.4),
                                "shuffled:caa": {"delta_log10_H": {"stat": 1, "p": 0.01, "K": 9, "null_p95_abs": 9}}})
    assert t["family"] == "covariance" and t["p"] == 0.30 and t["statistic"] == "meaning"
    assert analyze.strictest_test({}) is None
    assert analyze.strictest_test({"isotropic": {"delta_log10_H": {}}}) is None    # no meaning: not eligible


def test_holm_records_and_k_needed():
    recs = analyze.holm_records([{"p": 0.01, "K": 99}, {"p": 0.02, "K": 99}, {"p": 0.05, "K": 19}])
    assert [r["p_holm"] for r in recs] == pytest.approx([0.03, 0.04, 0.05])
    assert [r["passes"] for r in recs] == [True, True, True]
    assert all(r["m"] == 3 and r["k_needed"] == 59 for r in recs)        # ceil(3 / 0.05) - 1
    assert [r["k_enough"] for r in recs] == [True, True, False]
    assert analyze.holm_records([]) == []


def test_required_families_push_vs_curve():
    assert analyze.required_families("caa", "push") == ("covariance", "shuffled:caa")
    assert analyze.required_families("caa@horizon", "push") == ("covariance", "shuffled:caa")   # span not in refits
    assert analyze.required_families("curve-snap", "target") == ("shuffled:curve-snap",)


def test_required_null_test_takes_the_larger_p_and_needs_both_families():
    t = analyze.required_null_test("caa", "push", {"covariance": comp(1.0, 0.01, 99, 0.5),
                                                   "shuffled:caa": comp(1.0, 0.04, 19, 0.8),
                                                   "isotropic": comp(1.0, 0.5, 99, 2.0)})   # not required: ignored
    assert t["family"] == "covariance & shuffled:caa" and t["p"] == 0.04 and t["K"] == 19
    assert t["by_family"]["covariance"]["p"] == 0.01 and t["null_p95_abs"] == 0.8
    missing = analyze.required_null_test("caa", "push", {"covariance": comp(1.0, 0.01, 99, 0.5)})
    assert missing == {"family": None, "reason": "not run: shuffled:caa"}


def test_paired_meaning_difference_by_hand():
    # two pairs; per-item odd parts a = (1, 3, 2, 2), b = (0, 0, 1, 1): per-pair meaning a (2, 2), b (0, 1) -> d (2, 1)
    items = [{"pair_id": p, "near_first": nf} for p in (0, 1) for nf in (False, True)]
    rec = lambda odd: {"y_plus": np.array(odd, float), "y_minus": -np.array(odd, float)}
    d = analyze.paired_meaning_difference(items, rec([1, 3, 2, 2]), rec([0, 0, 1, 1]), B=200)
    assert d["diff"] == pytest.approx(1.5) and d["n_pairs"] == 2
    assert 1.0 <= d["ci"][0] <= d["ci"][1] <= 2.0                         # resampled means of (2, 1)
    assert analyze.paired_meaning_difference(items, rec([1, 3, 2, 2]), rec([0, 0, 1, 1]), B=0)["ci"] is None


def test_decide_needs_nulls_reward_and_min_effect():
    test = {"family": "covariance & shuffled:caa", "passes": True}
    arm = {"ci": {"meaning": [0.3, 0.9]}, "vs_reward": {"diff": 0.4, "ci": [0.1, 0.7], "n_pairs": 20}}
    ok = analyze.decide(test, arm, min_effect=0.2)
    assert ok["passes"] and ok["beats_reward"] and ok["clears_min_effect"] and ok["missing"] == []
    assert not analyze.decide(test, arm, min_effect=0.5)["passes"]        # interval's lower end 0.3 < 0.5
    assert not analyze.decide({**test, "passes": False}, arm)["passes"]   # Holm p above alpha
    worse = analyze.decide(test, {**arm, "vs_reward": {"diff": 0.1, "ci": [-0.2, 0.4], "n_pairs": 20}})
    assert worse["beats_reward"] is False and not worse["passes"]
    unchecked = analyze.decide(test, {"ci": {"meaning": [0.3, 0.9]}})     # reward control not run
    assert unchecked["beats_reward"] is None and unchecked["missing"] == ["beats_reward"] and not unchecked["passes"]


def test_primary_tests_only_methods_holm_and_untested_listed():
    res = {"caa": {"family": "method", "kind": "push", "x": 0.4}, "curve": {"family": "method", "kind": "target", "x": 1.0},
           "choice": {"family": "control", "kind": "push"}, "covariance[0]": {"family": "covariance", "kind": "push"}}
    both = {"covariance": comp(1.0, 0.01, 99, 0.5), "shuffled:caa": comp(1.0, 0.02, 99, 0.5)}
    comps = {"caa": both, "curve": {}, "choice": both}
    prim = analyze.primary_tests(res, comps)
    assert set(prim) == {"caa", "curve"}                                  # controls are not primary
    assert prim["caa"]["m"] == 1 and prim["caa"]["p"] == 0.02 and prim["caa"]["p_holm"] == pytest.approx(0.02)
    assert prim["caa"]["readout"] == "replay" and not prim["caa"]["provisional"]
    assert prim["curve"] == {"family": None, "readout": "replay", "reason": "not run: shuffled:curve at x = 1"}


def test_primary_tests_read_generation_when_it_ran_both_null_families():
    res = {"caa": {"family": "method", "kind": "push"}}
    replay_comps = {"caa": {"covariance": comp(1.0, 0.01, 99, 0.5), "shuffled:caa": comp(1.0, 0.01, 99, 0.5)}}
    gen = {"arms": {"caa": {"family": "method", "kind": "push"}},
           "comparisons": {"caa": {"covariance": comp(2.0, 0.05, 19, 0.5), "shuffled:caa": comp(2.0, 0.05, 19, 0.5)}}}
    prim = analyze.primary_tests(res, replay_comps, gen, thinking=True)
    assert prim["caa"]["readout"] == "generation" and prim["caa"]["stat"] == 2.0 and not prim["caa"]["provisional"]
    # the generation check ran only covariance: back to the replay, provisional with thinking on
    gen["comparisons"]["caa"].pop("shuffled:caa")
    prim = analyze.primary_tests(res, replay_comps, gen, thinking=True)
    assert prim["caa"]["readout"] == "replay" and prim["caa"]["provisional"] and prim["caa"]["stat"] == 1.0
    assert not analyze.primary_tests(res, replay_comps, gen, thinking=False)["caa"]["provisional"]


def test_gencheck_reward_is_a_control_and_gives_vs_reward(tmp_path):
    items = [{"uid": f"u{i}", "pair_id": i // 2, "near_first": bool(i % 2), "h_over_far_delay": 1.0 + i}
             for i in range(4)]

    def write(name, effect, family):               # family as old traces wrote it: reward labelled "method"
        for sign, s in (("+", 1), ("-", -1)):
            rows = [{"uid": f"u{i}", "y": s * effect, "family": family, "kind": "push", "k": None, "span": "all",
                     "x": 0.3} for i in range(4)]
            rv.write_jsonl_atomic(tmp_path / "gencheck" / f"{name}{sign}.jsonl", rows)

    (tmp_path / "gencheck").mkdir()
    rv.write_jsonl_atomic(tmp_path / "gencheck" / "none.jsonl", [{"uid": f"u{i}", "y": 0.0} for i in range(4)])
    write("caa", 1.0, "method")
    write("reward", 0.25, "method")
    got = analyze.gencheck_results(tmp_path, items, boot=20)["arms"]
    assert got["reward"]["family"] == "control" and "vs_reward" not in got["reward"]
    assert got["caa"]["vs_reward"]["diff"] == pytest.approx(0.75) and got["caa"]["vs_reward"]["n_pairs"] == 2
    assert got["caa"]["vs_reward"]["ci"] == pytest.approx([0.75, 0.75])



def test_gencheck_pairs_the_reward_at_the_method_strength(tmp_path):
    """PR 28 review: an arm with an =x override (caa@horizon=1.6) is compared with the reward run at that x only, and a
    method with no nulls at its x is listed as not run at that x."""
    items = [{"uid": f"u{i}", "pair_id": i // 2, "near_first": bool(i % 2), "h_over_far_delay": 1.0 + i}
             for i in range(4)]

    def write(name, effect, family, x, span):
        for sign, s in (("+", 1), ("-", -1)):
            rows = [{"uid": f"u{i}", "y": s * (effect + 0.1 * i), "family": family, "kind": "push", "k": None,
                     "span": span, "x": s * x} for i in range(4)]
            rv.write_jsonl_atomic(tmp_path / "gencheck" / f"{name}{sign}.jsonl", rows)

    (tmp_path / "gencheck").mkdir()
    rv.write_jsonl_atomic(tmp_path / "gencheck" / "none.jsonl", [{"uid": f"u{i}", "y": 0.0} for i in range(4)])
    write("caa@horizon", 2.0, "method", 1.6, "horizon")
    write("reward@horizon", 0.5, "control", 1.6, "horizon")
    write("covariance[0]@horizon", 0.1, "covariance", 1.6, "horizon")
    write("shuffled:caa[0]@horizon", 0.1, "shuffled:caa", 0.4, "horizon")   # at the calibrated strength only
    write("caa", 2.0, "method", 1.6, "from_horizon")
    write("reward", 0.5, "control", 0.4, "from_horizon")
    got = analyze.gencheck_results(tmp_path, items, boot=20)
    assert got["arms"]["caa@horizon"]["vs_reward"]["diff"] == pytest.approx(1.5)
    assert "vs_reward" not in got["arms"]["caa"]                         # its reward ran at 0.4, not 1.6
    prim = analyze.primary_tests({}, {}, got)
    assert prim["caa@horizon"] == {"family": None, "readout": "generation", "reason": "not run: shuffled:caa at x = 1.6"}

# ------------------------------------------------------------------ cells

def cell_items():
    """20 pairs: 10 near_only pairs at H/D 0.3 (letters), 10 both pairs at H/D 3 (digits)."""
    items = []
    for i in range(20):
        regime, r, style = ("near_only", 0.3, "letters") if i < 10 else ("both", 3.0, "digits")
        for nf in (True, False):
            items.append({"uid": f"v{i}-{nf}", "pair_id": f"v{i}", "near_first": nf, "h_over_far_delay": r,
                          "correct_option": "near" if r < 1 else "far", "regime": regime, "label_style": style})
    return items


def test_effect_cells_flags_an_opposite_cell_and_places_it_against_the_null(tmp_path):
    items = cell_items()
    # caa: +2 on near_only pairs, -0.5 on both pairs (overall meaning +0.75): the both cell is flagged
    effect = lambda its: np.array([2.0 if it["regime"] == "near_only" else -0.5 for it in its])
    write_out(tmp_path, items, {"caa": effect}, "verification")
    y0 = np.load(tmp_path / "arms" / "_none.npz")["y"]
    res = analyze.arm_results(tmp_path, items, y0)
    comps = analyze.compare_to_nulls(res)
    cells = analyze.effect_cells(tmp_path, items, y0, res, comps)
    rows = {c["regime"]: c for c in cells["caa"]}
    assert rows["near_only"]["meaning"] == pytest.approx(2.0) and rows["near_only"]["n_pairs"] == 10
    assert rows["near_only"]["hd_bin"] == "H/D < 1/2" and rows["both"]["hd_bin"] == "H/D > 2"
    assert rows["both"]["meaning"] == pytest.approx(-0.5) and rows["both"]["opposite_sign"]
    assert not rows["near_only"]["opposite_sign"]
    # isotropic draw i moves every item by 0.01 (i + 1): the band is the 5th-95th percentile of those
    band = [np.percentile(0.01 * (np.arange(K) + 1), q) for q in (5, 95)]
    assert rows["both"]["null_band"] == pytest.approx(band) and rows["both"]["null_family"] == "isotropic"
    assert rows["both"]["outside_band"] and rows["near_only"]["outside_band"]
    assert set(cells) == {"caa"}                                          # null draws get no cells of their own


# ------------------------------------------------------------------ strength stability and the calibration file

def write_cal_items(out, odd, xs, healthy, rule="target", target=1.0):
    n = odd.shape[1]
    np.savez(out / "calibration_items.npz", x=np.array(xs, float), odd=odd, healthy=np.array(healthy),
             uids=np.array([f"u{i}" for i in range(n)]), near_first=np.arange(n) % 2 == 0, rule_name=rule,
             target_logit=target)


def test_strength_stability_clear_and_borderline(tmp_path):
    rng = np.random.default_rng(0)
    xs = [0.1, 0.2, 0.4, 0.8]
    # the effect is 0.2, 0.5, 2.0, 3.0 logits with small noise: "target" picks 0.4 every time
    clear = np.array([m + 0.05 * rng.standard_normal(40) for m in (0.2, 0.5, 2.0, 3.0)])
    write_cal_items(tmp_path, clear, xs, [True] * 4)
    st = analyze.strength_stability(tmp_path, B=200)
    assert st["chosen_x"] == 0.4 and st["share_same_x"] == 1.0 and st["x_p5"] == st["x_p95"] == 0.4
    assert st["mean_odd_at_x_p5"] == pytest.approx(2.0, abs=0.05)
    # the effect at 0.4 sits on the 1-logit target with item noise 1: the pick splits between 0.4 and 0.8
    border = np.array([m + rng.standard_normal(40) for m in (0.2, 0.5, 1.0, 3.0)])
    write_cal_items(tmp_path, border, xs, [True] * 4)
    st = analyze.strength_stability(tmp_path, B=200)
    assert 0.1 < st["share_by_x"][0.4] < 0.9 and st["x_p5"] == 0.4 and st["x_p95"] == 0.8
    assert sum(st["share_by_x"].values()) == pytest.approx(1.0)


def test_strength_stability_peak_rule_ignores_a_noise_sign_at_small_x(tmp_path):
    rng = np.random.default_rng(1)
    # x = 0.1: no effect, item noise 1 (its sign is noise); 0.2: +1.5; 0.4: reversed to -2. "peak" should take 0.2.
    # A noise mean beyond replay_eval.SIGN_Z = 2 standard errors still counts as a sign (about 2.5% of resamples on
    # the negative side), so not every resample does; a rule that read the sign off x = 0.1 whatever its noise would
    # stop there about half the time
    odd = np.array([m + s * rng.standard_normal(40) for m, s in ((0.0, 1.0), (1.5, 0.1), (-2.0, 0.1))])
    write_cal_items(tmp_path, odd, [0.1, 0.2, 0.4], [True] * 3, rule="peak")
    st = analyze.strength_stability(tmp_path, B=200)
    assert st["chosen_x"] == 0.2 and st["share_same_x"] >= 0.9


def test_strength_stability_keeps_health_and_missing_file(tmp_path):
    assert analyze.strength_stability(tmp_path) is None
    odd = np.array([[0.2] * 10, [5.0] * 10])
    write_cal_items(tmp_path, odd, [0.1, 0.2], [True, False])            # 0.2 reaches the target but is unhealthy
    st = analyze.strength_stability(tmp_path, B=20)
    assert st["chosen_x"] == 0.1 and st["share_same_x"] == 1.0


class FakeCAA:
    def fit_uids(self):
        return [{"uid": f"u{i}", "fold": i % 2} for i in range(8)]

    def refit(self, activations, bank, uids):
        assert all(int(u[1:]) % 2 == 1 for u in uids)                    # fold 0 held out
        return SimpleNamespace(edit="edit", positions="all")


class FakeRep:
    """y(±x) = ±x · (item index + 1), label mass 0.99: the odd part of item i at x is x (i + 1)."""
    def run(self, items, edit, x, positions):
        return x * np.arange(1, len(items) + 1, dtype=float), np.full(len(items), 0.99)


def test_calibrate_saves_the_per_item_sweep(tmp_path, monkeypatch):
    items = [{"uid": f"u{i}", "split": "extraction", "regime": "both", "near_first": i % 4 == 0} for i in range(8)]
    rv.write_jsonl_atomic(tmp_path / "items.jsonl", items)
    monkeypatch.setitem(sys.modules, "steer.methods", SimpleNamespace(load=lambda d: FakeCAA()))
    monkeypatch.setattr(rv, "method_dirs", lambda methods, site: {"caa": "caa_dir"})
    args = SimpleNamespace(out=str(tmp_path), methods="m", site=None, calib_fold=0, activations="a", bank="b",
                           x_grid=[0.1, 0.5], min_mass_ratio=0.95, calib_rule="peak", target_logit=1.0, x_shift=1.0,
                           write_span="all")
    cal = rv.stage_calibrate(args, None, None, FakeRep())
    z = np.load(tmp_path / "calibration_items.npz")
    held = [it for it in items if int(it["uid"][1:]) % 2 == 0]
    assert z["uids"].tolist() == [it["uid"] for it in held]
    assert z["odd"] == pytest.approx(np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 1.0, 1.5, 2.0]]))
    assert z["near_first"].tolist() == [it["near_first"] for it in held]
    assert z["healthy"].tolist() == [True, True] and str(z["rule_name"]) == "peak"
    # the bootstrap reproduces the stage's own choice on the full sample
    assert analyze.strength_stability(tmp_path, B=10)["chosen_x"] == cal["x_push"]


# ------------------------------------------------------------------ analyze report card

def test_report_card_has_primary_cells_and_stability_sections(tmp_path):
    write_out(tmp_path, cell_items(), {"caa": 1.0, "reward": 0.4}, "verification",
              null_families=("covariance", "shuffled:caa"), controls=("reward",))
    (tmp_path / "calibration.json").write_text(json.dumps({"x_push": 0.3, "x_shift": 1.0, "fold": 0,
                                                            "target_logit": 1.0, "reached_target": True}))
    analyze.main(["--out", str(tmp_path), "--boot", "20"])
    rep = json.loads((tmp_path / "report.json").read_text())
    caa = rep["primary"]["caa"]
    assert caa["family"] == "covariance & shuffled:caa" and caa["p"] == pytest.approx(1 / (K + 1))
    assert caa["k_needed"] == 19 and caa["k_enough"]                      # m = 1
    assert caa["vs_reward"]["diff"] == pytest.approx(0.6) and caa["beats_reward"] and caa["clears_min_effect"]
    assert caa["readout"] == "replay" and caa["passes"] and set(rep["primary"]) == {"caa"}   # reward is no method
    assert rep["strength_stability"] is None and set(rep["cells"]) == {"caa", "reward"}
    md = (tmp_path / "report.md").read_text()
    assert "## Primary tests" in md and "exploratory (rank p, uncorrected" in md
    assert "| caa | replay | covariance: 0.05, 19; shuffled:caa: 0.05, 19 |" in md
    assert "## Where the effect sits" in md and "calibration_items.npz not found" in md


# ------------------------------------------------------------------ transfer report

def twin_type(banks, out, name, prompt_effect, twin_effect, n=12):
    """A type with n items: base (near first), swap and twin (near first, linked by twin_id) each."""
    rows, items = [], []
    for i in range(n):
        r = float(np.logspace(np.log10(0.4), np.log10(2.5), n)[i])
        correct = "far" if r > 1 else "near"
        for variant, nf in (("base", True), ("swap", False), ("twin", True)):
            uid = f"{name}_{i:03d}_{variant}"
            pair = f"{name}_{i:03d}" + ("_twin" if variant == "twin" else "")
            rec = row(uid, near_first=nf, variant=variant, pair=pair, correct=correct, r=r)
            rec["notes"]["twin_id"] = f"{name}_{i:03d}"
            rows.append(rec)
            items.append({"uid": uid, "pair_id": pair, "near_first": nf, "h_over_far_delay": r,
                          "correct_option": correct, "regime": "both", "label_style": "letters"})
    write_bank(banks / name, rows)
    effect = lambda its: np.array([twin_effect if it["uid"].endswith("_twin") else prompt_effect for it in its])
    write_out(out / name, items, {"caa": effect}, "transfer", null_families=("covariance", "shuffled:caa"),
              controls=("reward",))


def test_transfer_report_twins_primary_and_forest(tmp_path):
    t0, banks, out = tmp_path / "t0", tmp_path / "banks", tmp_path / "transfer"
    write_out(t0, cell_items(), {"caa": 1.0}, "verification", null_families=("covariance", "shuffled:caa"))
    (t0 / "calibration.json").write_text(json.dumps({"x_push": 0.3, "x_shift": 1.0}))
    twin_type(banks, out, "strong", prompt_effect=0.6, twin_effect=1.0)
    twin_type(banks, out, "weak", prompt_effect=0.005, twin_effect=1.0)
    args = SimpleNamespace(out=str(out), t0_out=str(t0), banks=str(banks))
    sel = {"types": {"strong": "expected to work (pilot)", "weak": "not expected to work"}}
    rep = te.stage_report(args, ["strong", "weak"], {}, sel, boot=50)

    d = rep["types"]["strong"]["prompts"]["twin_differences"]["caa"]
    assert d["n_twins"] == 12 and d["prompts_minus_twins"] == pytest.approx(-0.4)
    assert d["odd_prompts"] == pytest.approx(0.6) and d["odd_twins"] == pytest.approx(1.0)
    assert d["ci"] == pytest.approx([-0.4, -0.4])                         # no spread across twins
    ci = rep["types"]["strong"]["prompts"]["arms"]["caa"]["ci"]
    assert set(ci) == {"meaning", "odd_mean"} and ci["meaning"] == pytest.approx([0.6, 0.6])

    prim = {t["type"]: t for t in rep["primary"]}
    assert set(prim) == {"strong", "weak"} and all(t["m"] == 2 for t in prim.values())
    assert prim["strong"]["p"] == pytest.approx(1 / (K + 1)) and prim["strong"]["p_holm"] == pytest.approx(2 / (K + 1))
    assert prim["weak"]["p_holm"] > 0.05 and not prim["weak"]["passes"]
    # strong beats both nulls before Holm and the reward control (0 here), but Holm p = 2/20 > 0.05 with K = 19, m = 2
    assert prim["strong"]["beats_reward"] and prim["strong"]["vs_reward"]["diff"] == pytest.approx(0.6)
    assert not prim["strong"]["beats_nulls"] and not prim["strong"]["passes"] and not prim["strong"]["k_enough"]
    assert rep["t0_primary"]["caa"]["family"] == "covariance & shuffled:caa"
    assert rep["t0_primary"]["caa"]["beats_reward"] is None                # no reward arm in T0's run

    svg = (out / "transfer_effects_caa.svg").read_text()
    assert svg.startswith("<svg") and "T0 verification grid" in svg and "expected to work" in svg
    assert "(pilot)" not in svg                                           # the expectation's short form only
    md = (out / "transfer_report.md").read_text()
    assert "## Primary tests: transfer" in md and "## Prompts − twins" in md
    assert "![caa: meaning per type](transfer_effects_caa.svg)" in md


def test_hd_bin_puts_no_horizon_twins_in_their_own_bin():
    # no-horizon twins (15e5cce) carry h_over_far_delay = None; merge-full's resolution had dropped this case
    assert analyze.hd_bin(None) == "no horizon"
    assert [analyze.hd_bin(h) for h in (0.3, 1.0, 3.0)] == ["H/D < 1/2", "1/2 <= H/D <= 2", "H/D > 2"]
