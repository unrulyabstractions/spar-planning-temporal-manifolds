"""Curves for phase E, fitted on phase A's states (CPU): the horizon curve refitted on this run's fit prompts, a delay
curve (near and far delay tokens pooled), and N_RANDOM covariance-matched random-basis horizon curves (same recipe in
a random 4-dim basis). Also the principal angles between the curves. Writes bundles/extra_L{L}.npz.

    ~/miniconda3/envs/mp/bin/python curves.py ~/SPAR/results/cd/cd        # phase E curves
    ~/miniconda3/envs/mp/bin/python curves.py f ~/SPAR/results/cd/cd      # phase F curves (needs phase C)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "steering"))

from steer.manifold import GRID_POINTS, fit_manifold, local_linear  # noqa: E402

LAYERS = (8, 16)
K, BANDWIDTH = 4, 0.3            # the bundles' settings
N_RANDOM = 20
SEED = 1
FIT_REGIMES = ("near_only", "both")


def curve_in_basis(X, t, U):
    """The bundle recipe (per-duration means, local-linear curve) inside a fixed orthonormal basis U [d, k]."""
    tm = np.unique(t)
    means = np.stack([X[t == v].mean(0) for v in tm])
    counts = np.array([(t == v).sum() for v in tm], dtype=float)
    mu = means.mean(0)
    zm = (means - mu) @ U
    grid = np.linspace(tm.min(), tm.max(), GRID_POINTS)
    return {"mu": mu, "U": U, "t_grid": grid, "curve": local_linear(tm, zm, counts, grid, BANDWIDTH)}


def as_dict(man):
    return {"mu": man.mu, "U": man.U, "t_grid": man.t_grid, "curve": man.curve}


def angles(U1, U2):
    s = np.clip(np.linalg.svd(U1.T @ U2, compute_uv=False), -1, 1)
    return [round(float(np.degrees(np.arccos(v))), 1) for v in s]


def main():
    results = Path(sys.argv[1]).expanduser()
    bank = [json.loads(line) for line in open(HERE / "bank.jsonl")]
    A = np.load(results / "A_hidden.npz")
    fit = [i for i, r in enumerate(bank) if r["kind"] == "fit" and r["meta"]["regime"] in FIT_REGIMES]
    every_fit = [i for i, r in enumerate(bank) if r["kind"] == "fit"]
    rng = np.random.default_rng(SEED)
    report = {}
    for L in LAYERS:
        out = {}
        H = A[f"L{L}_horizon_last"].astype(np.float64)
        t_h = np.array([bank[i]["meta"]["t_h"] for i in fit])
        own = fit_manifold(H[fit], t_h, [f"{v:.4f}" for v in t_h], K, BANDWIDTH)
        out |= {f"own_{k}": v for k, v in as_dict(own).items()}
        Xd = np.concatenate([A[f"L{L}_near_last"][every_fit], A[f"L{L}_far_last"][every_fit]]).astype(np.float64)
        t_d = np.array([bank[i]["meta"]["t_near"] for i in every_fit] + [bank[i]["meta"]["t_far"] for i in every_fit])
        delay = fit_manifold(Xd, t_d, [f"{v:.4f}" for v in t_d], K, BANDWIDTH)
        out |= {f"delay_{k}": v for k, v in as_dict(delay).items()}
        Xc = H[fit] - H[fit].mean(0)
        for j in range(N_RANDOM):
            U = np.linalg.qr(Xc.T @ rng.standard_normal((len(fit), K)))[0]
            out |= {f"rand{j}_{k}": v for k, v in curve_in_basis(H[fit], t_h, U).items()}
        np.savez(HERE / f"bundles/extra_L{L:02d}.npz", **out)
        bundle = np.load(HERE / f"bundles/L{L:02d}.npz")
        report[f"L{L}"] = {"angles_bundle_vs_own": angles(bundle["U"], own.U),
                           "angles_horizon_vs_delay": angles(bundle["U"], delay.U),
                           "angles_own_vs_delay": angles(own.U, delay.U),
                           "delay_t_range": [float(delay.t_grid[0]), float(delay.t_grid[-1])],
                           "own_explained": np.round(own.explained, 3).tolist(),
                           "delay_explained": np.round(delay.explained, 3).tolist()}
    (results / "curves.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main_f():
    """Phase F curves: the bundle recipe inside dpc4 (phase C's delta basis), and PCA curves with k = 8 and 16, on
    this run's fit prompts at the horizon unit token. Writes bundles/f_L{L}.npz."""
    results = Path(sys.argv[2]).expanduser()
    bank = [json.loads(line) for line in open(HERE / "bank.jsonl")]
    A = np.load(results / "A_hidden.npz")
    fit = [i for i, r in enumerate(bank) if r["kind"] == "fit" and r["meta"]["regime"] in FIT_REGIMES]
    for L in LAYERS:
        H = A[f"L{L}_horizon_last"].astype(np.float64)
        t_h = np.array([bank[i]["meta"]["t_h"] for i in fit])
        out = {}
        dpc = np.load(results / f"C_bases_L{L}.npz")["dpc"]
        out |= {f"dpc_{k}": v for k, v in curve_in_basis(H[fit], t_h, dpc).items()}
        for k in (8, 16):
            man = fit_manifold(H[fit], t_h, [f"{v:.4f}" for v in t_h], k, BANDWIDTH)
            out |= {f"own{k}_{key}": v for key, v in as_dict(man).items()}
        np.savez(HERE / f"bundles/f_L{L:02d}.npz", **out)
        print(L, "saved")


if __name__ == "__main__":
    main_f() if sys.argv[1] == "f" else main()
