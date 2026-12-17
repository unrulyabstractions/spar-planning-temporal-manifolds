"""Synthetic checks for analysis/finish_audit/shift_arms.py: the shifted horizon, its clamping, and the four outcomes."""
from types import SimpleNamespace

import numpy as np

import analysis.finish_audit.shift_arms as sa

DLS = [-0.3, -0.1, 0.1, 0.3]


def fake_run(l, dlog, y_by_arm):
    """l: effective horizon per prompt; y_by_arm: arm -> [D, N] readouts ('none' gives the unedited row)."""
    def Y(arm, xs):
        assert list(xs) == DLS
        return np.tile(y_by_arm["none"], (len(xs), 1)) if arm == "none" else y_by_arm[arm]
    return SimpleNamespace(l=np.array(l), dlog=np.array(dlog), keep=np.ones(len(l), bool),
                           targets=lambda arm: [-0.2, 2.2], Y=Y)


def test_shift_is_clamped_to_the_targets_range():
    run = fake_run([0.0, 0.1], [-0.1, 1.0], {"none": np.zeros(2)})     # own horizons -0.1 and 1.1
    l_new, step = sa.shifted_l(run, DLS)
    assert np.allclose(step[:, 0], [-0.1, -0.1, 0.1, 0.3])             # -0.1 - 0.3 and -0.1 - 0.1 clamp at -0.2
    assert np.allclose(l_new[:, 1], [-0.2, 0.0, 0.2, 0.4])


def test_a_perfect_follower_crosses_and_an_inert_arm_does_not():
    l, dlog = np.array([0.05, -0.35, 0.45]), np.ones(3)       # own horizons inside the range: no clamping
    l_new = l[None, :] + np.array(DLS)[:, None]
    y0 = 5 * l
    run = fake_run(l, dlog, {"none": y0, "follower": 5 * l_new, "inert": np.tile(y0, (len(DLS), 1))})
    good, inert = sa.outcomes(run, "follower", DLS), sa.outcomes(run, "inert", DLS)
    hit, ok = good["cross_any"]
    assert ok.sum() == 2                       # only prompt 0 crosses: to -0.25 (dl -0.3) and -0.05 (dl -0.1)
    assert hit[ok].all() and good["moves"][0][good["moves"][1]].all()
    assert not inert["cross_any"][0][inert["cross_any"][1]].any()
    assert not inert["moves"][0][inert["moves"][1]].any()
    hit, ok = good["crossing"]                 # with the 0.2 margin only the crossing to -0.25 counts
    assert ok.sum() == 1 and hit[ok].all()
