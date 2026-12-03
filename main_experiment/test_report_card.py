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
