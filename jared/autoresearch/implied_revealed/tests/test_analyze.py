"""analyze.py's pieces on synthetic data: the switch fit and its statuses, the verbal parser, the probe's group
folds, the trace duration coder."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze as A  # noqa: E402

T = np.log10([1 / 12, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 100])


def test_switch_recovers_a_logistic():
    for t_star in (-0.7, 0.2, 1.3):
        y = 3.0 * (t_star - T) * 2.3                     # logit falls 3/decade·ln10 past t*
        f = A.fit_switch(T, y)
        assert f["status"] == "identifiable" and abs(f["t_star"] - t_star) < 0.02 and f["n_down"] == 1


def test_switch_statuses():
    assert A.fit_switch(T, np.full(len(T), 4.0))["status"] == "censored_high"
    assert A.fit_switch(T, np.full(len(T), 4.0))["t_star"] == T[-1]
    assert A.fit_switch(T, np.full(len(T), -4.0))["status"] == "censored_low"
    assert A.fit_switch(T, 5 * (T - 0.5))["status"] == "not_identifiable"           # rises with the delay
    order = np.random.default_rng(0).permutation(len(T))                             # order of input irrelevant
    y = 4 * (0.3 - T)
    assert abs(A.fit_switch(T[order], y[order])["t_star"] - A.fit_switch(T, y)["t_star"]) < 1e-6


def test_switch_with_a_spike_is_still_fit():
    y = 4 * (0.3 - T)
    y[8] = 3.0                                          # a string-match style spike past the switch
    f = A.fit_switch(T, y)
    assert f["n_down"] == 2 and f["n_up"] == 1 and f["status"] == "identifiable" and abs(f["t_star"] - 0.3) < 0.3


def test_parse_verbal():
    assert A.parse_verbal("20") == 20
    assert A.parse_verbal("1.5") == 1.5
    assert A.parse_verbal("6 months") == 0.5
    assert math.isclose(A.parse_verbal("5-20 years"), 10.0)
    assert A.parse_verbal("2 decades") == 20
    assert A.parse_verbal("0") == A.VERBAL_ZERO_YEARS
    assert A.parse_verbal("There is no time limit.") is None
    assert A.parse_verbal("Indefinite") is None
    assert A.parse_verbal("It depends") is None


def test_probe_folds_hold_out_whole_horizons():
    """Rows of one horizon share a fingerprint and the target is random per horizon: only a row-level split could
    look good. GroupKFold must report no skill."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 5)
    finger = rng.normal(size=(20, 50))
    X = finger[groups] + 0.01 * rng.normal(size=(100, 50))
    y = rng.normal(size=20)[groups]
    assert A.fit_probe(X, y, groups)["cv_r2"] < 0.2
    # and a real linear signal is found (more horizons than dimensions, so it is identifiable)
    groups = np.repeat(np.arange(60), 3)
    finger = rng.normal(size=(60, 10))
    X = finger[groups] + 0.01 * rng.normal(size=(180, 10))
    assert A.fit_probe(X, finger[groups] @ rng.normal(size=10), groups)["cv_r2"] > 0.9


def test_stated_years_skips_option_delays():
    text = "The far option pays in 8 years, but the horizon is about 4 years, so 6 months matters; one week too."
    got = A.stated_years(text, {7 / 365.25, 8.0})
    assert sorted(got) == [0.5, 4.0]
