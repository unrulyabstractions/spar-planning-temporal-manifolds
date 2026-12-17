"""Directions fitted at the horizon's tokens from thinking-off activations, for steer_horizon.py --directions. CPU.

    .venv/bin/python fit_site_directions.py --out results/directions_nothink

Which fitted directions read the horizon, and are they the choice direction? Reads the activations of a thinking-off
extraction run at the horizon's tokens (--horizon-acts) and at the last prompt token (--prompt-end-acts), the bank,
and the thinking-off baseline's choices (--responses). For the bank's extraction prompts that state a horizon it
fits, at three sites (the last horizon token, the mean over the horizon's tokens, the last prompt token) and every
layer, six unit directions:

    caa            mean(horizon >= 4 x far delay) - mean(horizon <= far delay / 4)
    caa_near_only  within the near_only regime: mean(top third of horizons) - mean(bottom third)
    probe          ridge regression of log10(horizon in days) on the activations
    probe_adj      the same after regressing regime, the two delays and the reward multiplier out of both
    choice         mean(chose far) - mean(chose near)
    reward         mean(reward multiplier >= 25) - mean(<= 5)

Writes <out>.npz (key "<site>/L<layer>/<name>", each fitted on all those prompts), <out>.json (per site and layer:
the typical activation norm, the raw CAA norm, the spread along each direction) and <out>.scores.jsonl (per site,
even layer and direction, with directions fitted on four fifths of the horizons and scored on the rest: Spearman
correlation of the projection with the horizon within each regime, cosine with the choice direction, and how well
the projection separates far from near choices). Prints the same table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pbank.records import read_jsonl
from steer import activations
from steer.fitting import log10_days
from steer.stats import ranks, spearman, unit

HERE = Path(__file__).resolve().parent

SITES = ("horizon_last", "horizon_mean", "prompt_end")
SCORED_LAYERS = list(range(2, 60, 2))
ALL_LAYERS = list(range(1, 60))
NAMES = ("caa", "caa_near_only", "probe", "probe_adj", "choice", "reward")
REGIMES = ("both", "near_only", "none")
RIDGE = 0.1          # ridge penalty, as a fraction of the mean diagonal of the kernel


def site_rows(site: str, bank: dict, horizon_acts: Path, prompt_end_acts: Path) -> tuple[list[str], object]:
    """(uids in row order, loader(layer) -> X [n, d] float64) for the extraction prompts that state a horizon."""
    if site == "prompt_end":
        d = prompt_end_acts
        index = read_jsonl(d / "index.jsonl")
        keep = [i for i, r in enumerate(index) if bank[r["uid"]]["split"] == "extraction" and bank[r["uid"]]["horizon"]]
        return [index[i]["uid"] for i in keep], lambda layer: activations.load(d, layer, "prompt_end").X[keep].astype(np.float64)
    d = horizon_acts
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
    r = ranks(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", type=Path, default=HERE.parent / "prompt_bank" / "data" / "t0_s0")
    p.add_argument("--horizon-acts", type=Path, default=HERE / "activations" / "gemma-4-31B-it-nothink__t0_s0__horizon",
                   help="activations at the horizon's tokens (extract.py --site horizon), thinking off")
    p.add_argument("--prompt-end-acts", type=Path, default=HERE / "activations" / "gemma-4-31B-it__t0_s0_nothink",
                   help="activations at the last prompt token, thinking off")
    p.add_argument("--responses", type=Path,
                   default=HERE.parent / "prompt_bank" / "runs" / "gemma-4-31B-it__t0_s0_nothink" / "responses.jsonl",
                   help="the thinking-off baseline's replies (the choice direction)")
    p.add_argument("--out", type=Path, required=True, help="prefix: writes <out>.npz, <out>.json, <out>.scores.jsonl")
    a = p.parse_args()
    bank = {r["uid"]: r for r in read_jsonl(a.bank / "prompts.jsonl")}
    resp = {r["uid"]: r for r in read_jsonl(a.responses)}
    rows_out, keep_dirs, meta = [], {}, {}
    for site in SITES:
        uids, loader = site_rows(site, bank, a.horizon_acts, a.prompt_end_acts)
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
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".scores.jsonl"), "w") as out:
        for row in rows_out:
            out.write(json.dumps(row) + "\n")
    np.savez(a.out.with_suffix(".npz"), **keep_dirs)
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")

    cand = [r for r in rows_out if r["direction"] in ("caa", "caa_near_only", "probe", "probe_adj") and 10 <= r["layer"] <= 40]
    reads = [r for r in cand if r["spearman_within_mean"] >= 0.5]
    passing = [r for r in reads if abs(r["cos_choice"]) <= 0.5]
    print(f"\nLayers 10..40, the four horizon candidates: {len(reads)} of {len(cand)} read the horizon "
          f"within regimes at >= 0.5; of those, {len(passing)} have |cosine with choice| <= 0.5")
    for site in SITES:
        best = max((r for r in passing if r["site"] == site), key=lambda r: r["spearman_within_mean"], default=None)
        if best:
            print(f"  best passing at {site}: layer {best['layer']} {best['direction']}: within-regime "
                  f"{best['spearman_within_mean']:+.2f}, cosine with choice {best['cos_choice']:+.2f}")


if __name__ == "__main__":
    main()
