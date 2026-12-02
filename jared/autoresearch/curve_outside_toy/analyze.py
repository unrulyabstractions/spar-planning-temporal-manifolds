"""Does the toy horizon curve organise Qwen3-8B states outside the toy prompt? (SPEC.md §4, CPU)

Reads the box arrays (`L{08,16,24,32}.npy`, `sites.jsonl`) and the saved toy curves (the `curve-displace` k = 4
bundles at `horizon_last`), and writes `analysis.json`; `figures.py` draws from it.

    ~/miniconda3/envs/mp/bin/python analyze.py ~/SPAR/results/curve/curve
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "steering"))

from steer.manifold import GRID_POINTS, Manifold, fit_manifold, local_linear  # noqa: E402

LAYERS = (8, 16, 24, 32)
BUNDLES = Path.home() / "SPAR/results/th/methods/Qwen3-8B"
BUNDLE = "curve-displace__Qwen3-8B__t0_s0__think__horizon__nonone_k4__L{L:02d}_horizon_last"
K, BANDWIDTH = 4, 0.3                 # the bundles' settings (fit.json)
FIT_REGIMES = ("near_only", "both")   # the bundles' `nonone` prompts
N_RANDOM_BASES = 50
N_PERMUTATIONS = 2000
N_BOOT = 2000
GATE_SPEARMAN = 0.9
SEED = 0


# ---- loading ----

def load_sites(results: Path):
    sites = [json.loads(line) for line in (results / "sites.jsonl").open()]
    arrays = {L: np.load(results / f"L{L:02d}.npy", mmap_mode="r") for L in LAYERS}
    return sites, arrays


def load_bundle(L: int) -> Manifold:
    return Manifold.load(BUNDLES / BUNDLE.format(L=L) / "arrays.npz")


def select(sites, **want):
    """Indices of sites whose fields (or meta fields, via `meta_<name>`) match; a tuple value means any of."""
    out = []
    for i, s in enumerate(sites):
        ok = True
        for key, value in want.items():
            got = s["meta"].get(key[5:]) if key.startswith("meta_") else s.get(key)
            if (got not in value) if isinstance(value, tuple) else (got != value):
                ok = False
                break
        if ok:
            out.append(i)
    return np.array(out, dtype=int)


# ---- measures ----

def curve_distance(man: Manifold, H: np.ndarray) -> np.ndarray:
    """Distance from each state's subspace coordinates to the nearest curve point."""
    Z = man.coords(H)
    d2 = (Z * Z).sum(1)[:, None] - 2 * Z @ man.curve.T + (man.curve * man.curve).sum(1)[None, :]
    return np.sqrt(np.maximum(d2.min(axis=1), 0))


def subspace_share(man: Manifold, H: np.ndarray) -> np.ndarray:
    """Share of each state's offset from the curve centre (h - mu) that lies in the curve's subspace."""
    D = H.astype(np.float64) - man.mu
    return (man.coords(H) ** 2).sum(1) / (D * D).sum(1)


def spearman(x, y) -> float:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def bootstrap_ci(x, y, rng) -> list[float]:
    n = len(x)
    stats = [spearman(x[b], y[b]) for b in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    return [round(float(np.nanpercentile(stats, q)), 3) for q in (2.5, 97.5)]


def permutation_p(x, y, rng) -> float:
    """One-sided: share of label shuffles with Spearman >= the real one."""
    real = spearman(x, y)
    null = np.array([spearman(x, rng.permutation(y)) for _ in range(N_PERMUTATIONS)])
    return float((1 + np.sum(null >= real)) / (1 + N_PERMUTATIONS))


def evaluate(man: Manifold, H: np.ndarray, t: np.ndarray, rng, reference_distance: float | None = None) -> dict:
    """Ordering, error and on-curve measures of states H [n, d] with labels t (log10 days, or any log scale)."""
    t_hat = man.project_t(H)
    lo, hi = man.t_range
    edge = 0.02                                       # decades: t-hat this close to an end counts as clamped
    inside = (t >= lo) & (t <= hi)
    dist = curve_distance(man, H)
    out = {"n": int(len(t)), "spearman": round(spearman(t_hat, t), 3), "ci": bootstrap_ci(t_hat, t, rng),
           "perm_p": round(permutation_p(t_hat, t, rng), 4),
           "median_abs_err_in_range": round(float(np.median(np.abs(t_hat - t)[inside])), 3) if inside.any() else None,
           "n_in_range": int(inside.sum()),
           "clamped_share": round(float(np.mean((t_hat <= lo + edge) | (t_hat >= hi - edge))), 3),
           "slope": round(float(np.polyfit(t, t_hat, 1)[0]), 3) if np.ptp(t) > 0 else None,
           "median_curve_distance": round(float(np.median(dist)), 2),
           "median_subspace_share": round(float(np.median(subspace_share(man, H))), 4)}
    if reference_distance:
        out["curve_distance_vs_toy"] = round(out["median_curve_distance"] / reference_distance, 2)
    return out


# ---- the toy curves: random-basis nulls and a prompt-end curve ----

def curve_in_basis(X: np.ndarray, t: np.ndarray, groups: list[str], U: np.ndarray) -> Manifold:
    """The fit's recipe (per-horizon means, local-linear curve) inside a given orthonormal basis U [d, k]."""
    names = sorted(set(groups), key=lambda g: t[groups.index(g)])
    rows = np.array([names.index(g) for g in groups])
    means = np.zeros((len(names), X.shape[1]))
    np.add.at(means, rows, X.astype(np.float64))
    counts = np.bincount(rows, minlength=len(names))
    means /= counts[:, None]
    tm = np.array([t[groups.index(g)] for g in names])
    mu = means.mean(axis=0)
    zm = (means - mu) @ U
    grid = np.linspace(tm.min(), tm.max(), GRID_POINTS)
    curve = local_linear(tm, zm, counts.astype(float), grid, BANDWIDTH)
    return Manifold(mu=mu, U=U, t_grid=grid, curve=curve, t_means=tm, z_means=zm, counts=counts,
                    bandwidth=BANDWIDTH, explained=np.full(U.shape[1], np.nan))


def random_bases(X: np.ndarray, n: int, k: int, rng) -> list[np.ndarray]:
    """Orthonormal k-dim bases drawn from the covariance of X (rows centred): Q of (X_c^T G), G Gaussian."""
    Xc = X.astype(np.float64) - X.mean(axis=0)
    return [np.linalg.qr(Xc.T @ rng.standard_normal((len(X), k)))[0] for _ in range(n)]


def principal_angles_deg(U1: np.ndarray, U2: np.ndarray) -> list[float]:
    s = np.clip(np.linalg.svd(U1.T @ U2, compute_uv=False), -1, 1)
    return [round(float(np.degrees(np.arccos(v))), 1) for v in s]


def grouped_cross_fit_t_hat(X, t, groups, folds=5, seed=SEED) -> np.ndarray:
    """t-hat of each row from a curve fitted without its horizon group (held-out horizons)."""
    names = sorted(set(groups))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(names, rng.permutation(len(names)) % folds))
    f = np.array([fold_of[g] for g in groups])
    t_hat = np.empty(len(t))
    for k in range(folds):
        train = f != k
        man = fit_manifold(X[train], t[train], [g for g, m in zip(groups, train) if m], K, BANDWIDTH)
        t_hat[~train] = man.project_t(X[~train])
    return t_hat


# ---- the readouts ----

EXPRESSION_CLASSES = {   # name: (selection, label field)
    "B0 horizon, fit regimes": (dict(bank="B0", role="horizon", meta_regime=FIT_REGIMES), "log10_days"),
    "B0 horizon, all": (dict(bank="B0", role="horizon"), "log10_days"),
    "B0 delays (same words, delay role)": (dict(bank="B0", role="delay"), "log10_days"),
    "B1 prospective duration": (dict(bank="B1", cls="prospective", role="duration"), "log10_days"),
    "B1 same duration, other unit": (dict(bank="B1", cls="same_duration", role="duration"), "log10_days"),
    "B1 past duration / age": (dict(bank="B1", role="past_duration"), "log10_days"),
    "B1 calendar year (last digit token)": (dict(bank="B1", role="calendar_year"), "log10_days"),
    "B1 non-temporal magnitude": (dict(bank="B1", role="magnitude"), "magnitude_log10"),
    "B2 prose, option delays": (dict(bank="B2", role="option_delay"), "log10_days"),
    "B2 prose, other durations": (dict(bank="B2", role="prose_duration"), "log10_days"),
    "B3 fixed delays vs persona scale": (dict(bank="B3", role="option_delay"), "context_log10_days"),
}
PROMPT_END_CLASSES = {
    "B0 prompt end (held-out horizons)": None,
    "B1 prospective": (dict(bank="B1", role="prompt_end", cls=("prospective", "same_duration")), "log10_days"),
    "B1 past / age": (dict(bank="B1", role="prompt_end", cls="past"), "log10_days"),
    "B1 calendar": (dict(bank="B1", role="prompt_end", cls="calendar"), "log10_days"),
    "B3 persona (implied scale)": (dict(bank="B3", role="prompt_end"), "log10_days"),
}


def labels(sites, idx, field):
    return np.array([sites[i][field] for i in idx], dtype=float)


def lexical(sites, H, man, idx_pro, idx_same, idx_past) -> dict:
    """Within-unit ordering, unit-only baseline, same-duration gaps, past vs prospective (B1)."""
    t = labels(sites, idx_pro, "log10_days")
    t_hat = man.project_t(H[idx_pro])
    units = [sites[i]["meta"]["unit"] for i in idx_pro]
    within = {}
    for u in sorted(set(units)):
        m = np.array([x == u for x in units])
        if len(set(t[m])) >= 3:
            within[u] = {"n_durations": len(set(t[m])), "spearman": round(spearman(t_hat[m], t[m]), 3)}
    onehot = np.array([[x == u for u in sorted(set(units))] for x in units], dtype=float)

    def r2(design):
        A = np.column_stack([design, np.ones(len(t))])
        resid = t - A @ np.linalg.lstsq(A, t, rcond=None)[0]
        return round(float(1 - resid.var() / t.var()), 3)

    pairs = defaultdict(list)
    for i in idx_same:
        pairs[sites[i]["meta"]["pair"]].append(man.project_t(H[[i]])[0])
    gaps = [abs(a - b) for a, b in pairs.values()]
    # past vs prospective at the same duration: mean t-hat offset
    pro_by_t = defaultdict(list)
    for ti, th in zip(t, t_hat):
        pro_by_t[round(ti, 4)].append(th)
    t_past = labels(sites, idx_past, "log10_days")
    th_past = man.project_t(H[idx_past])
    offsets = [th - np.mean(pro_by_t[round(ti, 4)]) for ti, th in zip(t_past, th_past) if round(ti, 4) in pro_by_t]
    return {"within_unit": within,
            "within_unit_mean_spearman": round(float(np.nanmean([v["spearman"] for v in within.values()])), 3),
            "r2_unit_only": r2(onehot), "r2_t_hat_only": r2(t_hat[:, None]), "r2_unit_plus_t_hat": r2(
                np.column_stack([onehot, t_hat])),
            "same_duration_median_gap_decades": round(float(np.median(gaps)), 3),
            "same_duration_pairs": {str(k): [round(float(x), 2) for x in v] for k, v in pairs.items()},
            "past_minus_prospective_median_offset_decades": round(float(np.median(offsets)), 3)}


def magnitude_by_kind(sites, H, man, idx) -> dict:
    t_hat = man.project_t(H[idx])
    mag = labels(sites, idx, "magnitude_log10")
    kinds = np.array([sites[i]["meta"]["kind"] for i in idx])
    return {k: {"spearman": round(spearman(t_hat[kinds == k], mag[kinds == k]), 3),
                "t_hat_range": [round(float(t_hat[kinds == k].min()), 2), round(float(t_hat[kinds == k].max()), 2)]}
            for k in sorted(set(kinds))}


def random_basis_null(sites, X_fit, t_fit, g_fit, H_by_class, t_by_class, rng) -> dict:
    """Spearman of each class under N_RANDOM_BASES covariance-matched 4-dim curves fitted on the same toy rows."""
    out = defaultdict(list)
    for U in random_bases(X_fit, N_RANDOM_BASES, K, rng):
        man = curve_in_basis(X_fit, t_fit, g_fit, U)
        for name, H in H_by_class.items():
            out[name].append(spearman(man.project_t(H), t_by_class[name]))
    return out


def analyze(results: Path, layers=LAYERS, n_random=N_RANDOM_BASES) -> dict:
    sites, arrays = load_sites(results)
    rng = np.random.default_rng(SEED)
    report = {"layers": {}}
    for L in layers:
        H_all = np.asarray(arrays[L], dtype=np.float64)
        man = load_bundle(L)
        fit_idx = select(sites, **EXPRESSION_CLASSES["B0 horizon, fit regimes"][0])
        t_fit = labels(sites, fit_idx, "log10_days")
        g_fit = [sites[i]["meta"]["horizon_grid_value"] for i in fit_idx]
        ref_dist = float(np.median(curve_distance(man, H_all[fit_idx])))
        layer = {"expression": {}, "prompt_end": {}}

        # convention check: our own refit on the re-extracted toy rows against the saved bundle
        refit = fit_manifold(H_all[fit_idx], t_fit, g_fit, K, BANDWIDTH)
        layer["refit_vs_bundle_principal_angles_deg"] = principal_angles_deg(refit.U, man.U)

        H_by, t_by = {}, {}
        for name, (want, field) in EXPRESSION_CLASSES.items():
            idx = select(sites, **want)
            t = labels(sites, idx, field)
            layer["expression"][name] = evaluate(man, H_all[idx], t, rng, ref_dist)
            H_by[name], t_by[name] = H_all[idx], t
        null = random_basis_null(sites, H_all[fit_idx], t_fit, g_fit, H_by, t_by, rng) if n_random else {}
        for name, values in null.items():
            v = np.array(values)
            real = layer["expression"][name]["spearman"]
            layer["expression"][name]["random_basis"] = {
                "median": round(float(np.nanmedian(v)), 3), "p95": round(float(np.nanpercentile(v, 95)), 3),
                "p": round(float((1 + np.sum(v >= real)) / (1 + len(v))), 3)}

        layer["lexical"] = lexical(sites, H_all, man, select(sites, bank="B1", cls="prospective", role="duration"),
                                   select(sites, bank="B1", cls="same_duration", role="duration"),
                                   select(sites, bank="B1", role="past_duration"))
        layer["magnitude_by_kind"] = magnitude_by_kind(sites, H_all, man, select(sites, bank="B1", role="magnitude"))

        # prompt end: a toy curve fitted at the prompt end (all B0 prompts with a horizon), then the natural banks
        pe_idx = select(sites, bank="B0", role="prompt_end")
        pe_idx = np.array([i for i in pe_idx if sites[i]["log10_days"] is not None])
        t_pe = labels(sites, pe_idx, "log10_days")
        g_pe = [sites[i]["meta"]["horizon_grid_value"] for i in pe_idx]
        pe_man = fit_manifold(H_all[pe_idx], t_pe, g_pe, K, BANDWIDTH)
        held = grouped_cross_fit_t_hat(H_all[pe_idx], t_pe, g_pe)
        layer["prompt_end"]["B0 prompt end (held-out horizons)"] = {
            "n": int(len(t_pe)), "spearman": round(spearman(held, t_pe), 3),
            "median_abs_err": round(float(np.median(np.abs(held - t_pe))), 3),
            "explained": [round(float(x), 3) for x in pe_man.explained],
            "angles_to_horizon_curve_deg": principal_angles_deg(pe_man.U, man.U)}
        pe_ref = float(np.median(curve_distance(pe_man, H_all[pe_idx])))
        for name, spec in PROMPT_END_CLASSES.items():
            if spec is None:
                continue
            idx = select(sites, **spec[0])
            layer["prompt_end"][name] = evaluate(pe_man, H_all[idx], labels(sites, idx, spec[1]), rng, pe_ref)
        report["layers"][str(L)] = layer
        print(f"L{L} done", flush=True)
    s16 = report["layers"].get("16", next(iter(report["layers"].values())))
    report["gate"] = {"spearman_B0_fit_regimes": s16["expression"]["B0 horizon, fit regimes"]["spearman"],
                      "threshold": GATE_SPEARMAN,
                      "passed": s16["expression"]["B0 horizon, fit regimes"]["spearman"] >= GATE_SPEARMAN}
    return report


def main():
    results = Path(sys.argv[1]).expanduser()
    report = analyze(results)
    (results / "analysis.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["gate"]))
    print(f"wrote {results / 'analysis.json'}")


if __name__ == "__main__":
    main()
