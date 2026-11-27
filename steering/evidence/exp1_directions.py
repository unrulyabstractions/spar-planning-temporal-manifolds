"""Experiment 1 (PLAN.md): which fitted directions read the horizon, and are they the choice direction? CPU only.

    cd steering && .venv/bin/python evidence/exp1_directions.py

Reads the thinking-off activations of 2026-11-26 (horizon tokens and the last prompt token), the bank, and the
thinking-off baseline's choices. Writes results/exp1.jsonl (one row per site, layer and direction), prints a table,
and writes results/directions_nothink.npz (git-ignored, regenerable): each direction fitted on the whole extraction
split, for every layer, for the GPU experiments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from steer import activations  # noqa: E402
from steer.fitting import log10_days  # noqa: E402
from steer.stats import spearman, unit  # noqa: E402

SITES = ("horizon_last", "horizon_mean", "prompt_end")
SCORED_LAYERS = list(range(2, 60, 2))
ALL_LAYERS = list(range(1, 60))
NAMES = ("caa", "caa_near_only", "probe", "probe_adj", "choice", "reward")
REGIMES = ("both", "near_only", "none")
RIDGE = 0.1          # ridge penalty, as a fraction of the mean diagonal of the kernel


def site_rows(site: str, bank: dict) -> tuple[list[str], object]:
    """(uids in row order, loader(layer) -> X [n, d] float64) for the extraction prompts that state a horizon."""
    if site == "prompt_end":
        d = C.STEERING / "activations" / C.RUN_OFF
        index = C.read_jsonl(d / "index.jsonl")
        keep = [i for i, r in enumerate(index) if bank[r["uid"]]["split"] == "extraction" and bank[r["uid"]]["horizon"]]
        return [index[i]["uid"] for i in keep], lambda layer: activations.load(d, layer, "prompt_end").X[keep].astype(np.float64)
    d = C.STEERING / "activations" / C.HORIZON_OFF
    sites = [s for s in activations.horizon_sites(d).values() if s["split"] == "extraction" and s["rows"]]
    if site == "horizon_last":
        rows = [s["rows"][-1] for s in sites]
        return [s["uid"] for s in sites], lambda layer: activations.load(d, layer, "horizon").X[rows].astype(np.float64)

    def mean(layer):
        X = activations.load(d, layer, "horizon").X
        return np.stack([X[s["rows"]].astype(np.float64).mean(0) for s in sites])
    return [s["uid"] for s in sites], mean


def ridge_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights w of the ridge regression of centred y on centred X (dual form; d is far larger than n)."""
    Xc, yc = X - X.mean(0), y - y.mean()
    K = Xc @ Xc.T
    return Xc.T @ np.linalg.solve(K + RIDGE * np.trace(K) / len(K) * np.eye(len(K)), yc)


def residualize(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """A minus its least-squares fit on Z (Z has an intercept column)."""
    return A - Z @ np.linalg.lstsq(Z, A, rcond=None)[0]


def fit_directions(X, f, rows) -> dict[str, np.ndarray]:
    """Unit directions fitted on `rows` (boolean). f: the per-prompt facts (arrays)."""
    X, t = X[rows], f["t"][rows]
    hd, regime, far, answered, mult, Z = (f[k][rows] for k in ("hd", "regime", "far", "answered", "mult", "Z"))
    out = {"caa": unit(X[hd >= 4].mean(0) - X[hd <= 0.25].mean(0))}
    m = regime == "near_only"
    lo, hi = np.quantile(t[m], [1 / 3, 2 / 3])
    out["caa_near_only"] = unit(X[m & (t >= hi)].mean(0) - X[m & (t <= lo)].mean(0))
    out["probe"] = unit(ridge_weights(X, t))
    out["probe_adj"] = unit(ridge_weights(residualize(X, Z), residualize(t, Z)))
    out["choice"] = unit(X[answered & far].mean(0) - X[answered & ~far].mean(0))
    out["reward"] = unit(X[mult >= 25].mean(0) - X[mult <= 5].mean(0))
    return out


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    from steer.stats import ranks
    r = ranks(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main() -> None:
    bank = C.bank()
    resp = {r["uid"]: r for r in C.read_jsonl(C.REPO / "prompt_bank" / "runs" / C.RUN_OFF / "responses.jsonl")}
    rows_out, keep_dirs, meta = [], {}, {}
    for site in SITES:
        uids, loader = site_rows(site, bank)
        recs = [bank[u] for u in uids]
        f = {"t": np.array([log10_days(r["horizon_grid_value"]) for r in recs]),
             "hd": np.array([r["h_over_far_delay"] for r in recs]),
             "regime": np.array([r["regime"] for r in recs]),
             "far": np.array([resp[u]["chosen_option"] == "far" for u in uids]),
             "answered": np.array([resp[u]["chosen_option"] in ("near", "far") for u in uids]),
             "mult": np.array([r["reward_multiplier"] for r in recs]),
             "years": np.array([r["horizon_unit"] == "years" for r in recs])}
        f["Z"] = np.column_stack([np.ones(len(recs))] + [(f["regime"] == g).astype(float) for g in REGIMES[1:]]
                                 + [np.log10([r["far"]["delay_years"] for r in recs]),
                                    np.log10([r["near"]["delay_years"] for r in recs]), np.log10(f["mult"])])
        groups = [r["horizon_grid_value"] for r in recs]
        order = sorted(set(groups), key=log10_days)
        fold_of = {g: i % 5 for i, g in enumerate(order)}            # whole horizons, interleaved along the grid
        folds = [np.array([fold_of[g] == k for g in groups]) for k in range(5)]
        print(f"\n{site}: {len(uids)} extraction prompts with a horizon, {len(order)} canonical horizons in 5 folds; "
              f"regimes {dict(zip(*np.unique(f['regime'], return_counts=True)))}; answered {int(f['answered'].sum())}, "
              f"chose far {int((f['far'] & f['answered']).sum())}; years-unit {int(f['years'].sum())}", flush=True)
        print(f"{'layer':>5} {'direction':14s} {'both':>6} {'near_o':>6} {'none':>6} {'mean':>6} {'years':>6} "
              f"{'cos_choice':>10} {'AUC_far|both':>12}", flush=True)
        for layer in ALL_LAYERS:
            X = loader(layer)
            full = fit_directions(X, f, np.ones(len(uids), bool))
            for name, v in full.items():
                keep_dirs[f"{site}/L{layer:02d}/{name}"] = v.astype(np.float32)
            meta[f"{site}/L{layer:02d}"] = {
                "typical_norm": float(np.linalg.norm(X, axis=1).mean()),
                "caa_raw_norm": float(np.linalg.norm(X[f["hd"] >= 4].mean(0) - X[f["hd"] <= 0.25].mean(0))),
                "sd_along": {name: float((X @ v).std()) for name, v in full.items()}}
            if layer not in SCORED_LAYERS:
                continue
            proj = {name: np.empty(len(uids)) for name in NAMES}
            cos = {name: [] for name in NAMES}
            for te in folds:
                dirs = fit_directions(X, f, ~te)
                for name in NAMES:
                    proj[name][te] = (X[te] - X[~te].mean(0)) @ dirs[name]
                    cos[name].append(float(dirs[name] @ dirs["choice"]))
            for name in NAMES:
                p = proj[name]
                within = {g: spearman(f["t"][f["regime"] == g], p[f["regime"] == g]) for g in REGIMES}
                both = (f["regime"] == "both") & f["answered"]
                row = {"site": site, "layer": layer, "direction": name, **{f"spearman_{g}": within[g] for g in REGIMES},
                       "spearman_within_mean": float(np.mean(list(within.values()))),
                       "spearman_years": spearman(f["t"][f["years"]], p[f["years"]]),
                       "cos_choice": float(np.mean(cos[name])), "auc_far_in_both": auc(p[both], f["far"][both])}
                rows_out.append(row)
                print(f"{layer:5d} {name:14s} {within['both']:+6.2f} {within['near_only']:+6.2f} {within['none']:+6.2f} "
                      f"{row['spearman_within_mean']:+6.2f} {row['spearman_years']:+6.2f} {row['cos_choice']:+10.2f} "
                      f"{row['auc_far_in_both']:12.2f}", flush=True)
    C.RESULTS.mkdir(exist_ok=True)
    with open(C.RESULTS / "exp1.jsonl", "w") as out:
        for row in rows_out:
            out.write(json.dumps(row) + "\n")
    np.savez(C.RESULTS / "directions_nothink.npz", **keep_dirs)
    (C.RESULTS / "directions_nothink.json").write_text(json.dumps(meta, indent=1) + "\n")

    cand = [r for r in rows_out if r["direction"] in ("caa", "caa_near_only", "probe", "probe_adj") and 10 <= r["layer"] <= 40]
    reads = [r for r in cand if r["spearman_within_mean"] >= 0.5]
    passing = [r for r in reads if abs(r["cos_choice"]) <= 0.5]
    print(f"\nPLAN rule (layers 10..40, the four horizon candidates): {len(reads)} of {len(cand)} read the horizon "
          f"within regimes at >= 0.5; of those, {len(passing)} have |cosine with choice| <= 0.5")
    for site in SITES:
        best = max((r for r in passing if r["site"] == site), key=lambda r: r["spearman_within_mean"], default=None)
        if best:
            print(f"  best passing at {site}: layer {best['layer']} {best['direction']}: within-regime "
                  f"{best['spearman_within_mean']:+.2f}, cosine with choice {best['cos_choice']:+.2f}")


if __name__ == "__main__":
    main()
