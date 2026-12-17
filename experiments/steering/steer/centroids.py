"""Centroids of the residual stream at one site, one per target horizon, and the vectors built from them.

A centroid is the mean activation, at one token and one layer, over prompts rewritten to state the same horizon.
Centroids at increasing targets trace a piecewise-linear curve. Everything here is numpy and model-free: it turns
captured activations into the per-prompt vectors that steer.edits.PatchEdit and RowEdit apply.

    c = Centroids.from_activations(targets, acts)     acts [targets, prompts, d], mean over the prompts given
    c.points[k]                                       replace: PatchEdit with donor = c.points[k][None]
    c.move(k, own)                                    displace: RowEdit("add") with vec = c.points[k] - c.at(own)
    c.line_step(t, own)                               the same move along the least-squares line through the centroids
    c.matched_line_step(k, own)                       ... rescaled to the length of c.move(k, own), prompt by prompt
    c.signed_replace_length(k, own, acts)             |c.points[k] - acts|: the length of replace's step, prompt by prompt
    c.basis(n)                                        RowEdit("subspace", basis): replace only the top-n coordinates

`own` is each prompt's own place on the target axis (the same quantity the targets are in); every method clamps it
to the range of the targets first. Where it comes from is the caller's choice: the horizon stated in the prompt's
text, or an estimate from the prompt's activation (c.nearest). Targets are in whatever unit the caller rewrote the prompts in (log10 of years, or of horizon over the
far option's delay); this module only requires that they increase.

Controls with the same interface: shuffled(rng) permutes which centroid belongs to which target; scaled gives
other directions (random_units) the length of the move (or of replace's step), prompt by prompt; leave_out(k) is the centroid at target k
rebuilt from its neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Centroids:
    targets: np.ndarray        # [T] increasing
    points: np.ndarray         # [T, d] float64

    def __post_init__(self):
        self.targets = np.asarray(self.targets, dtype=np.float64)
        self.points = np.asarray(self.points, dtype=np.float64)
        if self.targets.ndim != 1 or self.points.shape[:1] != self.targets.shape or self.points.ndim != 2:
            raise ValueError(f"targets {self.targets.shape} and points {self.points.shape} do not match [T] and [T, d]")
        if len(self.targets) < 2 or not np.all(np.diff(self.targets) > 0):
            raise ValueError("at least two targets, strictly increasing")

    @classmethod
    def from_activations(cls, targets, acts: np.ndarray, prompts=None) -> "Centroids":
        """acts [T, prompts, d]: the activation of each prompt rewritten to each target. prompts: the indices to
        average over (e.g. the prompts kept apart from the ones the edit is later scored on); default all."""
        acts = np.asarray(acts, dtype=np.float64)
        if acts.ndim != 3:
            raise ValueError(f"acts must be [targets, prompts, d], not {acts.shape}")
        return cls(targets, (acts if prompts is None else acts[:, list(prompts)]).mean(1))

    @property
    def lo(self) -> float:
        return float(self.targets[0])

    @property
    def hi(self) -> float:
        return float(self.targets[-1])

    def clip(self, t) -> np.ndarray:
        return np.clip(np.asarray(t, dtype=np.float64), self.lo, self.hi)

    def at(self, t) -> np.ndarray:
        """The curve at each t (clamped to the range of targets), linear between centroids: [len(t), d]. At a target
        the result is that centroid exactly."""
        t = np.atleast_1d(self.clip(t))
        i = np.clip(np.searchsorted(self.targets, t, side="right") - 1, 0, len(self.targets) - 2)
        frac = ((t - self.targets[i]) / (self.targets[i + 1] - self.targets[i]))[:, None]
        return (1 - frac) * self.points[i] + frac * self.points[i + 1]

    def _own(self, own) -> np.ndarray:
        return np.atleast_1d(self.clip(own))

    def move(self, k: int, own) -> np.ndarray:
        """Displacement from each prompt's own place on the curve to centroid k: [len(own), d]."""
        return self.points[k][None] - self.at(own)

    def shift(self, own, by: float) -> np.ndarray:
        """Displacement along the curve from own to own + by (both clamped): [len(own), d]."""
        own = self._own(own)
        return self.at(own + by) - self.at(own)

    # -- the straight-line counterparts --------------------------------------------------------------------------

    def slope(self) -> np.ndarray:
        """Least-squares slope of the centroids against the targets: [d], activation units per unit of target."""
        dt = self.targets - self.targets.mean()
        return (dt[:, None] * (self.points - self.points.mean(0))).sum(0) / (dt ** 2).sum()

    def fitted_line(self) -> np.ndarray:
        """The least-squares line through the centroids, at the targets: [T, d]."""
        return self.points.mean(0)[None] + (self.targets - self.targets.mean())[:, None] * self.slope()[None]

    def chord(self) -> np.ndarray:
        """The straight segment from the first centroid to the last, at the targets: [T, d]."""
        w = (self.targets - self.lo) / (self.hi - self.lo)
        return self.points[0][None] + w[:, None] * (self.points[-1] - self.points[0])[None]

    def line_step(self, t, own) -> np.ndarray:
        """(t - own) * slope per prompt, t clamped to the range: [len(own), d]. t: a number, or one per prompt
        (own + by for the counterpart of shift)."""
        own = self._own(own)
        return (self.clip(t) - own)[:, None] * self.slope()[None]

    def signed_move_length(self, k: int, own) -> np.ndarray:
        """|move(k, own)| per prompt, signed by the direction of travel along the target axis: [len(own)]."""
        own = self._own(own)
        return np.linalg.norm(self.move(k, own), axis=1) * np.sign(self.targets[k] - own)

    def matched_line_step(self, k: int, own) -> np.ndarray:
        """A step along the fitted line's direction with the length of move(k, own), prompt by prompt."""
        b = self.slope()
        return self.signed_move_length(k, own)[:, None] * (b / np.linalg.norm(b))[None]

    def signed_replace_length(self, k: int, own, acts) -> np.ndarray:
        """|points[k] - acts| per prompt, the length of the step that writing centroid k in place of each prompt's
        own activation (acts [len(own), d]) takes, signed like signed_move_length: [len(own)]. Unlike the move, it
        includes the prompt's distance from the curve, so it is not zero when the target is the prompt's own place;
        the sign is, so a step built from it is zero there too (as moveto's controls are)."""
        own = self._own(own)
        acts = np.asarray(acts, dtype=np.float64)
        if acts.shape != (len(own), self.points.shape[1]):
            raise ValueError(f"acts {acts.shape} is not [len(own), d] = [{len(own)}, {self.points.shape[1]}]")
        return np.linalg.norm(self.points[k][None] - acts, axis=1) * np.sign(self.targets[k] - own)

    def scaled(self, k: int, own, units: np.ndarray, lengths=None) -> np.ndarray:
        """Each unit direction (units [n, d]) scaled like matched_line_step: [n, len(own), d]. With random_units
        these are the random controls for move(k, own); the same units can be used at every target. lengths
        ([len(own)], signed) replaces move's signed length, e.g. signed_replace_length for the controls of
        replacing by centroid k."""
        units = np.asarray(units, dtype=np.float64)
        lengths = self.signed_move_length(k, own) if lengths is None else np.asarray(lengths, dtype=np.float64)
        return lengths[None, :, None] * units[:, None, :]

    # -- other views of the same centroids -----------------------------------------------------------------------

    def basis(self, n: int) -> np.ndarray:
        """Top-n principal directions of the centred centroids: [n, d], orthonormal rows."""
        if not 1 <= n <= min(len(self.targets) - 1, self.points.shape[1]):
            raise ValueError(f"n must be between 1 and {min(len(self.targets) - 1, self.points.shape[1])}")
        return np.linalg.svd(self.points - self.points.mean(0), full_matrices=False)[2][:n]

    def variance_share(self) -> np.ndarray:
        """Share of the centroids' variance on each principal direction."""
        s = np.linalg.svd(self.points - self.points.mean(0), compute_uv=False) ** 2
        return s / s.sum()

    def leave_out(self, k: int, gap: int = 1) -> np.ndarray:
        """Centroid k rebuilt without itself: the midpoint of the centroids `gap` places either side. [d]"""
        if not gap <= k < len(self.targets) - gap:
            raise ValueError(f"target {k} has no neighbours {gap} places either side")
        return 0.5 * (self.points[k - gap] + self.points[k + gap])

    def shuffled(self, rng: np.random.Generator) -> "Centroids":
        """The same centroids assigned to the targets in a random order (a control curve)."""
        return Centroids(self.targets, self.points[rng.permutation(len(self.targets))])

    def nearest(self, acts: np.ndarray) -> np.ndarray:
        """The target whose centroid is nearest to each activation: [len(acts)]. An estimate of a prompt's own place
        from its activation instead of from its text."""
        acts = np.asarray(acts, dtype=np.float64)
        d2 = ((acts[:, None, :] - self.points[None]) ** 2).sum(-1)
        return self.targets[d2.argmin(1)]


def random_units(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """n random unit vectors in d dimensions: [n, d]."""
    units = rng.standard_normal((n, d))
    return units / np.linalg.norm(units, axis=1, keepdims=True)
