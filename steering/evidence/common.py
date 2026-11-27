"""Shared by the evidence scripts (PLAN.md): bank facts, the free-plateau switch fit, bootstrap over pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEERING = HERE.parent
REPO = STEERING.parent
BANK = REPO / "prompt_bank" / "data" / "t0_s0"
RESULTS = HERE / "results"
RUN_OFF = "gemma-4-31B-it__t0_s0_nothink"
RUN_ON = "gemma-4-31B-it__t0_s0"
HORIZON_OFF = "gemma-4-31B-it-nothink__t0_s0__horizon"
HIGH_RETURN = 0.10
LOW_RETURN = 0.07


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def bank() -> dict[str, dict]:
    return {r["uid"]: r for r in read_jsonl(BANK / "prompts.jsonl")}


def rstar(rec: dict) -> float:
    """Implied annual return of waiting for the far option."""
    return rec["reward_multiplier"] ** (1 / (rec["far"]["delay_years"] - rec["near"]["delay_years"])) - 1


def log_ratio(rec: dict) -> float:
    """l = log10(H / D), from the bank's h_over_far_delay."""
    return float(np.log10(rec["h_over_far_delay"]))


def pair_number(rec: dict) -> int:
    return int(rec["pair_id"].lstrip("v"))


def selection_half(rec: dict) -> bool:
    """Verification pairs with an odd pair number: where layers and strengths are chosen."""
    return pair_number(rec) % 2 == 1


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


_LOCS = np.round(np.arange(-0.8, 0.8001, 0.005), 4)
_SLOPES = np.geomspace(2.0, 400.0, 24)


def fit4(l, p) -> dict:
    """Free-plateau switch fit: P = lo + (hi - lo) * sigmoid(s * (l - loc)), least squares.

    Done without an optimizer: for each (loc, s) on a grid (loc every 0.005 decades in [-0.8, 0.8], 24 slopes from 2
    to 400), lo and hi are the linear least-squares solution, clipped to [0, 1]; the grid point with the smallest
    squared error wins, and among exact ties (a steep switch between two grid values of l fits equally anywhere
    between them) the median loc is taken. Deterministic, and it cannot stop in a local minimum."""
    l, p = np.asarray(l, float), np.asarray(p, float)
    s = sigmoid(_SLOPES[None, :, None] * (l[None, None, :] - _LOCS[:, None, None]))      # [locs, slopes, n]
    n = len(l)
    ss, s1, sp, p1 = (s * s).sum(-1), s.sum(-1), (s * p).sum(-1), p.sum()
    # P = lo + d * s with d = hi - lo:  normal equations [[n, s1], [s1, ss]] [lo, d] = [p1, sp]
    det = n * ss - s1 * s1
    ok = det > 1e-9
    lo = np.where(ok, (ss * p1 - s1 * sp) / np.where(ok, det, 1), p.mean())
    d = np.where(ok, (n * sp - s1 * p1) / np.where(ok, det, 1), 0.0)
    lo_c, hi_c = np.clip(lo, 0, 1), np.clip(lo + d, 0, 1)
    sse = ((lo_c[..., None] + (hi_c - lo_c)[..., None] * s - p) ** 2).sum(-1)
    sse = np.where(hi_c >= lo_c, sse, np.inf)               # a rising switch only
    best = sse.min()
    ties = np.argwhere(sse <= best + 1e-9)
    i, j = ties[len(ties) // 2]
    return {"loc": float(np.median(_LOCS[ties[:, 0]])), "slope": float(_SLOPES[j]), "lo": float(lo_c[i, j]),
            "hi": float(hi_c[i, j]), "sse": float(best)}


def pair_bootstrap(pair_ids: list[str], n: int, seed: int = 0):
    """Yield index arrays that resample whole pairs (both option orders together)."""
    ids = sorted(set(pair_ids))
    members = {g: [i for i, q in enumerate(pair_ids) if q == g] for g in ids}
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.array([i for g in rng.choice(ids, len(ids)) for i in members[g]])


def interval(values, level: float = 0.95) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, 1 - (1 - level) / 2))
