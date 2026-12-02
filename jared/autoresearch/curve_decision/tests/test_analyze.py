"""Planted checks for the readouts in analyze.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze import binned_r2, grid, switch_point  # noqa: E402


def test_switch_point_finds_a_planted_step():
    t = np.linspace(1, 5, 17)
    y = 4 / (1 + np.exp(-(t - 3.3) / 0.1)) - 2
    assert switch_point(t, y) == pytest.approx(3.3, abs=0.125)      # half the grid step: a step fit

    assert switch_point(t, -y) == pytest.approx(3.3, abs=0.125)      # decreasing too
    assert np.isnan(switch_point(t, 0.1 * y))                        # under 1 logit of range: no switch


def test_binned_r2_prefers_the_variable_that_made_y():
    rng = np.random.default_rng(0)
    th = rng.uniform(1, 5, 2000)
    tf = rng.choice([2.8, 3.3, 3.6, 4.0, 4.3], 2000)
    groups = [str(v) for v in tf]
    y = np.tanh(3 * (th - tf))
    assert binned_r2(th - tf, y, groups) > 0.95
    assert binned_r2(th - tf, y, groups) > binned_r2(th, y, groups) + 0.1


def grid_rows(fn, n_bases=5):
    t = np.linspace(1, 5, 8)
    return [{"uid": f"b{k}", "t": a, "t_far": b, "y": fn(a, b) + k} for k in range(n_bases) for a in t for b in t]


def test_grid_tells_difference_from_additive():
    diff = grid(grid_rows(lambda a, b: np.tanh(3 * (a - b))), {})
    add = grid(grid_rows(lambda a, b: np.tanh(2 * (a - 3)) + 0.5 * np.tanh(2 * (b - 3))), {})
    assert diff["r2_difference"] > 0.99 and diff["r2_additive"] < 0.9
    assert add["r2_additive"] > 0.99 and add["r2_difference"] < 0.9
