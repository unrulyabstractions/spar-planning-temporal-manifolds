"""The analysis on planted data: states on a known curve must read Spearman ~1 and pass the gate; states that ignore
their labels must read ~0 with a large permutation p.

    cd jared/autoresearch/curve_outside_toy && ~/miniconda3/envs/mp/bin/python -m pytest -q tests/test_analyze.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import analyze as an  # noqa: E402

D = 24
RNG = np.random.default_rng(1)
BASIS = np.linalg.qr(RNG.standard_normal((D, 4)))[0]


def on_curve(t, noise=0.05):
    """A bent 4-dim curve in log-time, embedded in D dims, plus isotropic noise."""
    c = np.stack([t, np.sin(t), np.cos(t), 0.2 * t * t], axis=1) * 3
    return c @ BASIS.T + noise * RNG.standard_normal((len(t), D))


PLANTED = {"B1 prospective duration", "B1 same duration, other unit", "B1 past duration / age",
           "B2 prose, option delays", "B0 delays (same words, delay role)", "B2 prose, other durations",
           "B1 calendar year (last digit token)"}


def make_sites(tmp: Path):
    sites, states = [], []

    def add(n, planted, prompt_end_planted, **fields):
        t = RNG.uniform(1.0, 5.0, n)
        grid = np.round(t * 4) / 4                    # 17 groups, like a horizon grid
        for ti, gi in zip(grid, grid):
            base = {"uid": f"u{len(sites)}", "bank": fields["bank"], "cls": fields.get("cls", "x"),
                    "meta": {"regime": "both", "horizon_grid_value": f"g{gi}", "unit": f"u{int(ti)}",
                             "pair": len(sites) // 4, "kind": "k"}}
            label = {"log10_days": float(ti)} if fields["role"] != "magnitude" else {
                "log10_days": None, "magnitude_log10": float(ti)}
            if fields["role"] == "option_delay" and fields["bank"] == "B3":
                label["context_log10_days"] = float(ti)
            sites.append({**base, "role": fields["role"], **label})
            states.append(on_curve(np.array([ti]))[0] if planted else 3 * RNG.standard_normal(D))
            sites.append({**base, "role": "prompt_end", "log10_days": float(ti)})
            states.append(on_curve(np.array([ti]))[0] if prompt_end_planted else 3 * RNG.standard_normal(D))

    add(300, True, True, bank="B0", role="horizon")
    add(60, True, True, bank="B0", role="delay")
    # prompt ends that ignore their labels, so a class that mixes them in with the expression tokens fails
    add(60, True, False, bank="B1", cls="prospective", role="duration")
    add(24, True, False, bank="B1", cls="same_duration", role="duration")
    add(40, True, True, bank="B1", cls="past", role="past_duration")
    add(30, True, True, bank="B1", cls="calendar", role="calendar_year")
    add(40, False, False, bank="B1", cls="magnitude", role="magnitude")
    add(40, True, False, bank="B2", role="option_delay")
    add(40, True, False, bank="B2", role="prose_duration")
    add(60, False, False, bank="B3", role="option_delay")
    H = np.array(states, dtype=np.float32)
    for L in an.LAYERS:
        np.save(tmp / f"L{L:02d}.npy", H)
    with (tmp / "sites.jsonl").open("w") as f:
        for s in sites:
            f.write(json.dumps(s) + "\n")
    fit = [i for i, s in enumerate(sites) if s["bank"] == "B0" and s["role"] == "horizon"]
    return an.fit_manifold(H[fit].astype(float), np.array([sites[i]["log10_days"] for i in fit]),
                           [sites[i]["meta"]["horizon_grid_value"] for i in fit], an.K, an.BANDWIDTH)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("planted")
    man = make_sites(tmp)
    original = an.load_bundle
    an.load_bundle = lambda L: man
    old = an.N_PERMUTATIONS, an.N_BOOT
    an.N_PERMUTATIONS, an.N_BOOT = 200, 100
    try:
        yield an.analyze(tmp, layers=(16,), n_random=5)
    finally:
        an.load_bundle = original
        an.N_PERMUTATIONS, an.N_BOOT = old


def test_gate_passes_on_planted_curve(report):
    assert report["gate"]["passed"]
    assert report["layers"]["16"]["refit_vs_bundle_principal_angles_deg"][0] < 1


def test_planted_classes_read_as_ordered(report):
    expr = report["layers"]["16"]["expression"]
    for name in PLANTED:
        assert expr[name]["spearman"] > 0.95, name
        assert expr[name]["perm_p"] < 0.01, name


def test_noise_classes_read_as_unordered(report):
    expr = report["layers"]["16"]["expression"]
    for name in ("B1 non-temporal magnitude", "B3 fixed delays vs persona scale"):
        assert abs(expr[name]["spearman"]) < 0.4, name
        assert expr[name]["perm_p"] > 0.01, name


def test_prompt_end(report):
    pe = report["layers"]["16"]["prompt_end"]
    assert pe["B0 prompt end (held-out horizons)"]["spearman"] > 0.95
    assert pe["B1 past / age"]["spearman"] > 0.95
    assert abs(pe["B1 prospective"]["spearman"]) < 0.4
    assert abs(pe["B3 persona (implied scale)"]["spearman"]) < 0.4


def test_noise_sits_off_the_curve(report):
    expr = report["layers"]["16"]["expression"]
    assert expr["B1 non-temporal magnitude"]["curve_distance_vs_toy"] > 5
    assert expr["B1 prospective duration"]["curve_distance_vs_toy"] < 2
