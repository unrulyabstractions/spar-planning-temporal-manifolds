"""Tests for report_card.py: synthetic runs with known answers, plus a regression check against Alan's numbers
(RESULTS2.md, experiments 14-15), skipped when data/alan/ has not been fetched (./fetch_alan_data.sh)."""

import json
from pathlib import Path

import numpy as np
import pytest

import report_card as rc

HERE = Path(__file__).resolve().parent
TARGETS = [round(-0.2 + 0.1 * k, 4) for k in range(25)]


def make_run(tmp_path, n_pairs=40, seed=0, arms=None, low_return_pairs=0):
    """Pairs of prompts (both option orders) with far delay 10 years (log10 = 1); readouts given by `arms`:
    name -> f(eff, rng) giving y per (target, prompt)."""
    rng = np.random.default_rng(seed)
    items = []
    for p in range(n_pairs):
        low = p < low_return_pairs
        l = float(rng.uniform(-0.6, 0.6))
        for nf in (True, False):
            items.append({"uid": f"v{p:03d}-{nf}", "pair_id": f"v{p:03d}", "near_first": nf, "regime": "near_only",
                          "rstar": 0.03 if low else 0.2, "l": l, "d_far": 10.0, "selection_half": False})
    N = len(items)
    dlog = np.ones(N)
    eff = np.array(TARGETS)[:, None] - dlog[None, :]
    lows = np.array([it["rstar"] < rc.LOW_RETURN for it in items])
    rows = [{"exp": "0", "arm": "unsteered", "layer": None, "where": "", "x": 0.0,
             "y": list(np.where(np.array([it["l"] for it in items]) > 0, 3.0, -3.0))}]
    for name, f in (arms or {}).items():
        Y = f(eff, rng)
        Y = np.where(lows[None, :], -5.0, Y)          # low-return prompts stay on near unless the arm pushes
        if name.startswith("push"):
            Y = np.full_like(Y, 5.0)
        layer, where = (None, "") if name == "text" else (20, "last")
        for t, y in zip(TARGETS, Y):
            rows.append({"exp": "9a", "arm": name, "layer": layer, "where": where, "x": t, "y": list(map(float, y))})
    d = tmp_path / "run"
    d.mkdir()
    (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (d / "readout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


perfect = lambda eff, rng: np.where(eff > 0, 4.0, -4.0)
coin = lambda eff, rng: rng.choice([-4.0, 4.0], size=eff.shape)


def test_perfect_arm_follows_everything_and_beats_nulls(tmp_path):
    arms = {"replace": perfect, "text": perfect, **{f"randto{j}": coin for j in range(19)}}
    d = make_run(tmp_path, arms=arms)
    out = rc.score(rc.Run(d, "9a", 20), arms=("replace",), comparators=("none", "text"), B=200)
    f = out["arms"]["replace"]["follows"]
    assert f.est == 1.0 and f.lo == 1.0
    assert out["arms"]["replace"]["agree_text"].est == 1.0
    nl = out["nulls"]["replace vs random (size-matched)"]
    assert nl["K"] == 19 and nl["p"] == pytest.approx(0.05) and 0.4 < nl["null_median"] < 0.6


def test_margin_excludes_targets_near_the_boundary(tmp_path):
    d = make_run(tmp_path, n_pairs=5, arms={"replace": perfect})
    run = rc.Run(d, "9a", 20)
    S = rc.Scorer(run, 10, 0, 0.2)
    # far delay at log10 = 1; targets within 0.2 of it (0.9, 1.0, 1.1 -> 0.8..1.2 exclusive of +-0.2) are dropped
    counted_targets = [t for t in TARGETS if abs(t - 1.0) >= 0.2 - 1e-9]
    assert S.n_counted("replace", TARGETS) == len(counted_targets) * run.N


def test_push_fails_the_return_check(tmp_path):
    d = make_run(tmp_path, n_pairs=40, low_return_pairs=10, arms={"replace": perfect, "push": perfect, "text": perfect})
    out = rc.score(rc.Run(d, "9a", 20), arms=("replace", "push"), comparators=("none", "text"), B=100)
    ret = out["splits"]["far share when the target says far fits (low-return / high-return)"]
    assert ret["replace"][0].est == 0.0          # horizon edit leaves low-return prompts on near
    assert ret["push"][0].est == 1.0             # a push toward far does not
    cross = out["splits"]["crossing / same-side"]
    assert cross["replace"][1].est == 1.0 and cross["push"][1].est < 0.7   # push breaks same-side pairs


def test_bootstrap_resamples_pairs_together():
    W = rc.pair_weights(["a", "a", "b", "b", "c", "c"], B=50, seed=1)
    assert W.shape == (51, 6) and (W[0] == 1).all()
    assert (W[1:, 0] == W[1:, 1]).all() and (W[1:, 2] == W[1:, 3]).all()
    assert (W[1:].sum(1) == 6).all()


def test_paired_difference_is_zero_for_identical_arms(tmp_path):
    d = make_run(tmp_path, arms={"replace": coin, "text": perfect})
    run = rc.Run(d, "9a", 20)
    out = rc.score(run, arms=("replace",), comparators=("replace",), B=100)
    s = out["diffs"]["replace - replace"]["follows"]
    assert s.est == 0 and s.lo == 0 and s.hi == 0


ALAN = HERE / "data" / "alan" / "gpu_nothink"


@pytest.mark.skipif(not (ALAN / "readout.jsonl").exists(), reason="run ./fetch_alan_data.sh first")
def test_reproduces_alans_layer20_numbers():
    out = rc.score(rc.Run(ALAN, "9a", 20), B=300)
    A = out["arms"]
    # RESULTS2.md / analysis2.txt, report half, layer 20
    for arm, want in (("replace", 0.871), ("moveto", 0.872), ("own", 0.863), ("text", 0.904), ("none", 0.535),
                      ("lineto_m", 0.817), ("fitline", 0.799), ("lineto", 0.657)):
        assert A[arm]["follows"].est == pytest.approx(want, abs=6e-4), arm
    d = out["diffs"]["moveto - lineto_m"]["follows"]
    assert d.est == pytest.approx(0.055, abs=1e-3) and 0.02 < d.lo < 0.04 and 0.07 < d.hi < 0.095
    cross = out["splits"]["crossing / same-side"]
    assert cross["replace"][0].est == pytest.approx(0.906, abs=6e-4) and cross["replace"][0].n == 556


def test_crossing_direction_split(tmp_path):
    d = make_run(tmp_path, n_pairs=40, arms={"replace": perfect})
    out = rc.score(rc.Run(d, "9a", 20), arms=("replace",), comparators=("none",), B=50)
    dir_ = out["splits"]["crossing direction (toward far / toward near)"]["replace"]
    assert dir_[0].est == 1.0 and dir_[1].est == 1.0 and dir_[0].n > 0 and dir_[1].n > 0
    # unedited readout follows the prompt's own side, so it never follows a crossing in either direction
    none = out["splits"]["crossing direction (toward far / toward near)"]["none"]
    assert none[0].est == 0.0 and none[1].est == 0.0


def test_crossing_direction_catches_a_one_way_arm(tmp_path):
    d = make_run(tmp_path, n_pairs=40, arms={"replace": lambda eff, rng: np.full_like(eff, 4.0)})
    out = rc.score(rc.Run(d, "9a", 20), arms=("replace",), comparators=("none",), B=50)
    toward_far, toward_near = out["splits"]["crossing direction (toward far / toward near)"]["replace"]
    assert toward_far.est == 1.0 and toward_near.est == 0.0


def _add(d, rows=(), meta=None, exp="9a"):
    with open(d / "readout.jsonl", "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    if meta is not None:
        (d / f"meta_exp{exp}.json").write_text(json.dumps(meta))


def test_gates_from_rows_and_meta(tmp_path):
    d = make_run(tmp_path, n_pairs=40, arms={"replace": perfect})
    run0 = rc.Run(d, "9a", 20, subset="all")
    y0 = run0.y0
    donor = -y0                                     # mirror donors read the other way
    patch = donor.copy()
    patch[:4] = y0[:4]                              # 4 of 80 prompts don't follow the donor: 95%
    # the layout steer_horizon.py writes: the check inside the experiment's section
    meta = {"exp9a": {"centroid_bank": "t0_s0", "n_centroid_prompts": 464,
                      "centroid_prompts_left_out_same_text_as_an_item": ["x1", "x2"],
                      "generation_check": {"prompts": [f"u{k}" for k in range(60)], "arms": {
                          "unsteered": {"n": 60, "parsed": 60, "agree": 60},
                          "9a:text:+1.0": {"n": 60, "parsed": 60, "agree": 60},
                          "9a:replace:+1.0": {"n": 60, "parsed": 58, "agree": 56}}}}}
    _add(d, [{"exp": "0", "arm": "donor_prompt:mirror", "layer": None, "where": "", "x": 0.0, "y": list(map(float, donor))},
             {"exp": "3", "arm": "mirror", "layer": 13, "where": "all", "x": 1.0, "y": list(map(float, patch))}], meta)
    g = rc.gates(rc.Run(d, "9a", 20, subset="all"))
    assert g["G1"]["gap"] == pytest.approx(1.0) and g["G1"]["pass"]
    assert g["G2"]["parsed"] == 178 and g["G2"]["agree"] == 176 and g["G2"]["n_prompts"] == 60 and g["G2"]["pass"]
    assert g["G2"]["by_arm"]["replace"]["agree"] == 56 and not g["G2"]["missing_arms"]
    assert g["G3"]["n_valid"] == 80 and g["G3"]["follows_donor"] == pytest.approx(0.95) and g["G3"]["pass"]
    assert g["G4"]["left_out_same_text"] == 2
    md = rc.to_markdown(rc.score(rc.Run(d, "9a", 20, subset="all"), arms=("replace",), comparators=("none",), B=20))
    assert "G3 donor patch (L13)" in md and "G2 readout = choice" in md


def test_gates_absent_without_the_files(tmp_path):
    d = make_run(tmp_path, n_pairs=10, arms={"replace": perfect})
    g = rc.gates(rc.Run(d, "9a", 20))
    assert set(g) == {"G1"}
    md = rc.to_markdown(rc.score(rc.Run(d, "9a", 20), arms=("replace",), comparators=("none",), B=20))
    for k in ("G2", "G3", "G4"):
        assert f"| {k} | not found in the run's files | | MISSING |" in md


def test_drop_pairs_and_shared_pairs(tmp_path):
    d = make_run(tmp_path, n_pairs=10, arms={"replace": perfect})
    run = rc.Run(d, "9a", 20, subset="all", drop_pairs=["v000", "v001", "nope"])
    assert run.dropped == ["v000", "v001"] and run.keep.sum() == 16
    out = rc.score(run, arms=("replace",), comparators=("none",), B=20)
    assert out["n_pairs"] == 8 and "2 pairs left out" in rc.to_markdown(out)

    def bank(name, recs):
        p = tmp_path / name
        p.mkdir()
        (p / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        return p
    rec = lambda pid, h, dfar, split="verification": {"pair_id": pid, "split": split, "horizon_years": h,
                                                      "far": {"delay_years": dfar}}
    test = bank("test", [rec("v001", 10.71, 30.0), rec("v002", 5.0, 30.0), rec("v003", 2.0, 10.0)])
    other = bank("other", [rec("v009", 10.71, 30.0), rec("v010", 2.0, 20.0), rec("x1", 5.0, 30.0, "extraction")])
    assert rc.shared_pairs(test, other) == ["v001"]


def test_g2_is_per_arm_not_pooled(tmp_path):
    """Pooled over the 11 checked arms the agreement passes 95%, but replace alone is at 91.7%: G2 fails."""
    d = make_run(tmp_path, n_pairs=40, arms={"replace": perfect})
    arms = {"unsteered": {"n": 60, "parsed": 60, "agree": 60}}
    for t in ("+0.4", "+0.8", "+1.2", "+1.6", "+2.0"):
        arms[f"9a:text:{t}"] = {"n": 60, "parsed": 60, "agree": 60}
        arms[f"9a:replace:{t}"] = {"n": 60, "parsed": 60, "agree": 55}
    _add(d, meta={"generation_check": {"prompts": [f"u{k}" for k in range(60)], "arms": arms}})
    g = rc.gates(rc.Run(d, "9a", 20, subset="all"))["G2"]
    print(f"pooled {g['agree']}/{g['parsed']} = {g['agree_share']:.3f}; replace {g['by_arm']['replace']['agree_share']:.3f}")
    assert g["agree_share"] >= 0.95 and g["by_arm"]["replace"]["agree_share"] == pytest.approx(55 / 60)
    assert g["by_arm"]["text"]["pass"] and g["by_arm"]["unsteered"]["pass"] and not g["by_arm"]["replace"]["pass"]
    assert not g["pass"]
    # an arm the rule needs but the check did not run fails the gate too
    del arms["unsteered"]
    _add(d, meta={"generation_check": {"prompts": [f"u{k}" for k in range(60)], "arms": arms}})
    g = rc.gates(rc.Run(d, "9a", 20, subset="all"))["G2"]
    assert g["missing_arms"] == ["unsteered"] and not g["pass"]


def test_replace_sized_null_families_are_ranked(tmp_path):
    coin = lambda eff, rng: rng.standard_normal(eff.shape)
    d = make_run(tmp_path, n_pairs=40, arms={"replace": perfect, **{f"randrep{j}": coin for j in range(19)},
                                             **{f"shufrep{j}": coin for j in range(19)}})
    out = rc.score(rc.Run(d, "9a", 20, subset="all"), arms=("replace",), comparators=("none",), B=20)
    print(sorted(out["nulls"]))
    for fam in ("random (replace-sized)", "shuffled curve (replace form)"):
        r = out["nulls"][f"replace vs {fam}"]
        assert r["K"] == 19 and r["p"] == pytest.approx(0.05)
    assert not any("size-matched" in k for k in out["nulls"])        # no randtoJ arms in this run


def test_near_ties_count_as_misses_on_the_same_pairs(tmp_path):
    """An arm that always has the right sign but only by 0.5 logit follows on 100% of pairs, and on 0% once a
    near-tie counts as a miss; the difference and the null rank carry both."""
    weak = lambda eff, rng: 0.5 * np.sign(eff)
    coin = lambda eff, rng: 3.0 * rng.choice([-1.0, 1.0], size=eff.shape)
    d = make_run(tmp_path, n_pairs=30, arms={"replace": perfect, "weak": weak, **{f"randto{j}": coin for j in range(19)}})
    out = rc.score(rc.Run(d, "9a", 20, subset="all"), arms=("replace", "weak"), comparators=("none",), B=50)
    w = out["diffs"]["weak - none"]
    print(f"weak - none: {w['follows'].pts()} | ties as misses {w['ties_as_misses'].pts()}")
    assert out["arms"]["weak"]["follows"].est == 1.0
    assert w["ties_as_misses"].est == pytest.approx(w["follows"].est - 1.0, abs=1e-9)   # weak 100% -> 0%; none's |y| > 1
    r = out["nulls"]["weak vs random (size-matched)"]
    assert r["p"] == pytest.approx(0.05) and r["arm_ties_as_misses"] == 0.0 and r["p_ties_as_misses"] == 1.0
    assert out["nulls"]["replace vs random (size-matched)"]["p_ties_as_misses"] == pytest.approx(0.05)
    assert "as misses" in rc.to_markdown(out)
