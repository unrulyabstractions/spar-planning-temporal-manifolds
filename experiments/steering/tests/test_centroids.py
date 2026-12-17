"""steer/centroids.py: the curve through the centroids and the vectors built from it (numpy, no model)."""

import numpy as np
import pytest

from steer.centroids import Centroids, random_units

D = 12


def arc(T=9, seed=0):
    """Centroids on a curved path (a quarter turn in a random plane plus a drift), targets 0.25 apart."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D, 3)))
    t = np.arange(T) * 0.25
    P = np.stack([np.cos(t), np.sin(t), 0.4 * t], 1) @ Q.T * 5 + rng.standard_normal(D)
    return Centroids(t, P)


def line(T=7, seed=1):
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal(D), rng.standard_normal(D)
    t = np.linspace(-1.0, 2.0, T)
    return Centroids(t, a[None] + t[:, None] * b[None]), b


def test_from_activations_averages_the_chosen_prompts():
    rng = np.random.default_rng(2)
    acts = rng.standard_normal((4, 10, D))
    c = Centroids.from_activations([0, 1, 2, 3], acts, prompts=[1, 3, 5])
    print(f"max |centroid - mean of prompts 1,3,5| {np.abs(c.points - acts[:, [1, 3, 5]].mean(1)).max():.2e}")
    assert np.allclose(c.points, acts[:, [1, 3, 5]].mean(1), atol=1e-12)
    assert np.allclose(Centroids.from_activations([0, 1, 2, 3], acts).points, acts.mean(1), atol=1e-12)
    with pytest.raises(ValueError):
        Centroids([0, 1, 1], rng.standard_normal((3, D)))                 # targets must increase
    with pytest.raises(ValueError):
        Centroids([0, 1], rng.standard_normal((3, D)))


def test_curve_is_exact_at_targets_linear_between_and_clamped_outside():
    c = arc()
    assert np.array_equal(c.at(c.targets), c.points)                      # exact, not just close
    mid = c.at([0.125, 0.875])
    assert np.allclose(mid, [(c.points[0] + c.points[1]) / 2, (c.points[3] + c.points[4]) / 2], atol=1e-12)
    out = c.at([-5.0, 99.0])
    print(f"at(-5) equals first centroid: {np.array_equal(out[0], c.points[0])}; at(99) equals last: {np.array_equal(out[1], c.points[-1])}")
    assert np.array_equal(out[0], c.points[0]) and np.array_equal(out[1], c.points[-1])


def test_move_lands_on_the_centroid_and_shift_follows_the_curve():
    c = arc()
    own = np.array([0.1, 0.6, 1.9, -3.0, 7.0])                           # the last two are outside the range
    for k in (0, 4, 8):
        assert np.allclose(c.at(own) + c.move(k, own), c.points[k][None], atol=1e-12)
    assert np.allclose(c.at(own) + c.shift(own, 0.3), c.at(np.clip(own, c.lo, c.hi) + 0.3), atol=1e-12)
    assert np.allclose(c.shift(own, 0.0), 0.0)
    # at the top of the range there is nowhere further to go
    assert np.allclose(c.shift([c.hi, 7.0], 0.5), 0.0)


def test_on_a_straight_line_the_line_arms_equal_the_curve_arms():
    c, b = line()
    own = np.array([-0.7, 0.0, 0.33, 1.9])
    print(f"slope error {np.abs(c.slope() - b).max():.2e}; fitted line error {np.abs(c.fitted_line() - c.points).max():.2e}")
    assert np.allclose(c.slope(), b, atol=1e-10)
    assert np.allclose(c.fitted_line(), c.points, atol=1e-10) and np.allclose(c.chord(), c.points, atol=1e-10)
    for k in (0, 3, 6):
        assert np.allclose(c.line_step(c.targets[k], own), c.move(k, own), atol=1e-10)
        assert np.allclose(c.matched_line_step(k, own), c.move(k, own), atol=1e-10)
    assert np.allclose(c.line_step(own + 0.4, own), c.shift(own, 0.4), atol=1e-10)
    for k in range(1, 6):
        assert np.allclose(c.leave_out(k), c.points[k], atol=1e-10)       # the midpoint of neighbours is the point itself
    assert c.variance_share()[0] > 1 - 1e-12


def test_on_a_curve_the_line_arms_differ_and_the_matched_step_has_the_move_length():
    c = arc()
    own = np.array([0.1, 0.6, 1.9])
    k = 7
    move, matched, plain = c.move(k, own), c.matched_line_step(k, own), c.line_step(c.targets[k], own)
    n = lambda v: np.linalg.norm(v, axis=1)
    print(f"|move| {n(move).round(3)}, |matched line| {n(matched).round(3)}, |plain line| {n(plain).round(3)}")
    assert np.allclose(n(matched), n(move), atol=1e-12)                   # same length, prompt by prompt
    assert not np.allclose(matched, move, atol=1e-2)                      # different direction
    assert np.all(n(c.fitted_line() - c.points) .max() > 1e-2)
    # the matched step points up the line when the target is above the prompt, down when below
    sign = (matched @ c.slope())
    assert np.all(sign[own < c.targets[k]] > 0) and np.all(sign[own > c.targets[k]] < 0)
    # a target equal to the prompt's own place needs no step
    assert np.allclose(c.matched_line_step(k, [c.targets[k]]), 0.0) and np.allclose(c.move(k, [c.targets[k]]), 0.0)
    assert not np.allclose(c.leave_out(4), c.points[4], atol=1e-3)
    assert np.allclose(c.leave_out(4, gap=2), 0.5 * (c.points[2] + c.points[6]))
    with pytest.raises(ValueError):
        c.leave_out(0)


def test_controls_keep_size_and_content_but_not_structure():
    c = arc()
    own = np.array([0.1, 0.6, 1.9])
    units = random_units(5, D, np.random.default_rng(0))
    r = c.scaled(7, own, units)
    lengths = np.linalg.norm(r, axis=2)
    print(f"random steps: shape {r.shape}; lengths per control {lengths.round(3).tolist()}")
    assert r.shape == (5, 3, D)
    assert np.allclose(lengths, np.linalg.norm(c.move(7, own), axis=1)[None], atol=1e-12)
    assert np.allclose(np.linalg.norm(units, axis=1), 1.0)
    assert np.array_equal(random_units(5, D, np.random.default_rng(0)), units)          # reproducible from the seed
    assert np.allclose(r[2, 1], np.linalg.norm(c.move(7, own[1:2])) * np.sign(c.targets[7] - own[1]) * units[2])
    s = c.shuffled(np.random.default_rng(3))
    assert np.array_equal(s.targets, c.targets)
    assert sorted(map(tuple, s.points)) == sorted(map(tuple, c.points)) and not np.array_equal(s.points, c.points)


def test_basis_is_orthonormal_and_spans_the_centroids():
    c = arc()
    B = c.basis(3)
    X = c.points - c.points.mean(0)
    resid = np.abs(X - X @ B.T @ B).max()
    print(f"B B^T - I: {np.abs(B @ B.T - np.eye(3)).max():.2e}; residual of the centred centroids off span(B): {resid:.2e}")
    assert np.allclose(B @ B.T, np.eye(3), atol=1e-12) and resid < 1e-10                # the arc lives in 3 dimensions
    assert np.abs(X - X @ c.basis(1).T @ c.basis(1)).max() > 1e-2
    with pytest.raises(ValueError):
        c.basis(0)


def test_nearest_reads_a_prompts_place_from_its_activation():
    c = arc()
    rng = np.random.default_rng(4)
    acts = c.points[[2, 5, 8]] + 0.01 * rng.standard_normal((3, D))
    print(f"nearest targets {c.nearest(acts).tolist()} for centroids 2, 5, 8 plus noise")
    assert np.array_equal(c.nearest(acts), c.targets[[2, 5, 8]])


def test_replace_sized_controls_have_replaces_length_and_leave_moveto_controls_unchanged():
    c = arc()
    own = np.array([0.1, 0.6, 1.9, c.targets[7]])
    rng = np.random.default_rng(4)
    acts = c.at(own) + 0.7 * rng.standard_normal((len(own), D))         # each prompt a little off the curve
    k = 7
    L = c.signed_replace_length(k, own, acts)
    print(f"replace step lengths {np.abs(L).round(3).tolist()}; move lengths "
          f"{np.linalg.norm(c.move(k, own), axis=1).round(3).tolist()}")
    # the length is that of the step replace takes: from the prompt's activation to centroid k
    assert np.allclose(np.abs(L[:3]), np.linalg.norm(c.points[k][None] - acts[:3], axis=1), atol=1e-12)
    # it is the move plus the prompt's offset from its own place on the curve (which can point either way, so
    # replace's step is not always the longer one)
    assert np.allclose(c.points[k][None] - acts, c.move(k, own) + (c.at(own) - acts), atol=1e-12)
    # signed by the direction of travel; zero where the target is the prompt's own place (as for moveto's controls)
    assert np.array_equal(np.sign(L), np.sign(c.targets[k] - own))
    units = random_units(5, D, np.random.default_rng(0))
    r = c.scaled(k, own, units, lengths=L)
    assert r.shape == (5, len(own), D)
    assert np.allclose(np.linalg.norm(r, axis=2), np.abs(L)[None], atol=1e-12)
    assert np.allclose(r[2, 1], L[1] * units[2])
    # without lengths, scaled is unchanged: the moveto-sized controls
    assert np.array_equal(c.scaled(k, own, units), c.signed_move_length(k, own)[None, :, None] * units[:, None, :])
    with pytest.raises(ValueError):
        c.signed_replace_length(k, own, acts[:2])
