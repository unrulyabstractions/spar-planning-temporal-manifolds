"""Synthetic checks for analysis/curve_vs_line.py and its cross-model copy analysis/finish_audit/curve_vs_line.py:
the logistic slope and the per-target point choice (both), and the repeated cross-fit (main script only)."""
from types import SimpleNamespace

import numpy as np
import pytest

import analysis.curve_vs_line as cvl
import analysis.finish_audit.curve_vs_line as cvl_xmodel

BOTH_SCRIPTS = pytest.mark.parametrize("mod", [cvl, cvl_xmodel], ids=["main", "finish_audit"])


@BOTH_SCRIPTS
def test_logistic_fits_recovers_slope_per_weight_row(mod):
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, 20000)
    far = (rng.random(x.size) < 1 / (1 + np.exp(-(0.3 + 2.5 * x)))).astype(float)
    W = np.vstack([np.ones(x.size), 2 * np.ones(x.size)])      # doubling every weight must not move the fit
    b = mod.logistic_fits(x, far, W)
    assert np.allclose(b, 2.5, atol=0.15)
    assert abs(b[0] - b[1]) < 1e-3


def fake_scorer(ts, dlog):
    run = SimpleNamespace(keep=np.ones(len(dlog), bool), N=len(dlog))
    return SimpleNamespace(run=run, eff=lambda t: np.array(t)[:, None] - dlog[None, :])


@BOTH_SCRIPTS
def test_choose_points_keeps_a_correct_arm_and_remaps_a_shifted_one(mod):
    ts = [round(0.1 * k, 1) for k in range(11)]                 # targets 0.0 .. 1.0
    dlog = np.linspace(0.05, 0.95, 40)                           # boundaries between targets
    S = fake_scorer(ts, dlog)
    correct = np.array(ts)[:, None] - dlog[None, :]              # chooses far exactly when the target says so
    shifted = np.vstack([correct[4:], correct[-1:].repeat(4, 0)])  # point k behaves like target k + 4 (0.4 decades)
    items = np.ones(len(dlog), bool)
    assert (mod.choose_points(S, correct, ts, items) == np.arange(len(ts))).all()

    def follows(y):
        eff = S.eff(ts)
        ok = np.abs(eff) >= mod.MARGIN - 1e-9
        return ((y > 0) == (eff > 0))[ok].mean()

    j = mod.choose_points(S, shifted, ts, items)
    assert follows(shifted) < 0.9
    assert follows(shifted[j]) > follows(shifted)
    # targets from 0.4 on have a point that acts within the 0.2 margin of them, so they follow perfectly
    eff = S.eff(ts)[4:]
    ok = np.abs(eff) >= mod.MARGIN - 1e-9
    assert (((shifted[j][4:] > 0) == (eff > 0))[ok]).all()


def test_repeated_crossfit_uses_distinct_splits_and_split_text_takes_the_median():
    run = SimpleNamespace(pair=[f"p{k // 3}" for k in range(60)])  # 20 pairs of 3 items
    folds = [cvl.pair_folds(run, seed) for seed in range(cvl.N_SPLITS)]
    assert all(len(set(f)) == 2 for f in folds)
    assert len({tuple(f) for f in folds}) > 1                        # seeds give different splits, not one repeated
    samples = [np.array([0.1 * k, 0.1 * k - 0.05, 0.1 * k + 0.05]) for k in (1, 2, 9)]   # [estimate, two draws]
    text = cvl.split_text(samples, "pts")
    assert text.startswith("+20.0 [") and "splits +10.0 to +90.0" in text      # median estimate 0.2, min-max 0.1 to 0.9
