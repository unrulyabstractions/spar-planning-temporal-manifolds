"""Probe readout of round 4's states (implied.py states): what horizon the model holds for a phrase with no number.

Fit on T0's extraction prompts (explicit horizons): log10 years from the state at the horizon's last token (the
unit), with two probes:
  dpc4   least squares on round 3's top 4 delta directions (the coordinates patch:dpc4 writes)
  ridge  ridge on the full state, alpha by leave-one-horizon-out CV on the fit prompts
Checked on T0 offset 0 (explicit, held out). Then read at the phrase's last token: every implied rung (Spearman of
the read horizon against the life events' order), every vague rung, both open phrasings. A second pair of probes,
fit at the prompt's last token, reads the no-horizon twins and the other conditions there.

Usage: implied_readout.py STATES.npz DELTA_BASIS.npz [--layer 16] [--json OUT]
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

ALPHAS = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]


def ridge(X, y, alpha):
    mu, ym = X.mean(0), y.mean()
    Xc = X - mu
    if X.shape[1] <= X.shape[0]:
        w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    else:                    # more dims than prompts: the dual form, an n x n solve
        w = Xc.T @ np.linalg.solve(Xc @ Xc.T + alpha * np.eye(X.shape[0]), y - ym)
    return lambda Z: (Z - mu) @ w + ym


def fit_ridge_cv(X, y, groups):
    """Ridge with alpha chosen by leave-one-horizon-out CV (whole horizons held out: memory probe-cv-leaks)."""
    best = None
    for a in ALPHAS:
        err = []
        for g in np.unique(groups):
            tr, te = groups != g, groups == g
            err.append(((ridge(X[tr], y[tr], a)(X[te]) - y[te]) ** 2).mean())
        if best is None or np.mean(err) < best[0]:
            best = (np.mean(err), a)
    return ridge(X, y, best[1]), best[1]


def r2(pred, y):
    return 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("states")
    p.add_argument("delta_basis")
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--json")
    a = p.parse_args()
    z = np.load(a.states)
    meta = json.loads(str(z["meta"]))
    Vt4 = np.load(a.delta_basis)["Vt"][:4]
    group = np.array([m["group"] for m in meta])
    years = np.array([m.get("log10_years", np.nan) for m in meta], dtype=float)
    out = {}
    for site in ("phrase", "last"):
        H = z[f"{site}_L{a.layer}"].astype(np.float64)
        fit, held = group == "fit", group == "explicit"
        horizon_groups = np.round(years[fit], 3)
        probes = {"dpc4": ridge(H[fit] @ Vt4.T, years[fit], 1e-6)}
        probes["ridge"], alpha = fit_ridge_cv(H[fit], years[fit], horizon_groups)
        feats = {"dpc4": lambda M: M @ Vt4.T, "ridge": lambda M: M}
        res = {"ridge_alpha": alpha}
        print(f"\n### site {site}, L{a.layer} (ridge alpha {alpha})")
        for name, probe in probes.items():
            read = lambda mask: probe(feats[name](H[mask]))
            r = {"fit_r2": r2(read(fit), years[fit]), "explicit_r2": r2(read(held), years[held]),
                 "explicit_spearman": spearmanr(read(held), years[held])[0]}
            rows = defaultdict(list)
            for g in ("implied", "vague", "open", "nh"):
                mask = group == g
                if not mask.any() or np.isnan(H[mask]).any():
                    continue
                pred = read(mask)
                for m, v in zip([m for m in meta if m["group"] == g], pred):
                    rows[(g, m.get("rung", 0), m.get("phrase"))].append(v)
            r["read"] = {f"{g}[{rung}] {ph}": {"mean_log10": float(np.mean(v)), "years": float(10 ** np.mean(v)),
                                               "sd": float(np.std(v)), "n": len(v)}
                         for (g, rung, ph), v in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1]))}
            imp = [(k[1], np.mean(v)) for k, v in rows.items() if k[0] == "implied"]
            if imp:
                r["implied_rung_spearman"] = spearmanr([i for i, _ in imp], [m for _, m in imp])[0]
            res[name] = r
            print(f"  {name}: fit R2 {r['fit_r2']:.2f}, held-out explicit R2 {r['explicit_r2']:.2f} "
                  f"(Spearman {r['explicit_spearman']:.2f}); implied rung order Spearman "
                  f"{r.get('implied_rung_spearman', float('nan')):.2f}")
            for k, v in r["read"].items():
                print(f"    {k[:60]:60} {v['years']:9.2f} y  (log10 {v['mean_log10']:+.2f} +- {v['sd']:.2f})")
        out[site] = res
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
