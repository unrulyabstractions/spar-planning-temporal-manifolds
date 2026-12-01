"""Same data as curve_k.py, but (a) per-component eigenvalues of the horizon means against a shuffled-horizon null
in absolute units, and (b) folds that hold out whole horizons (see memory probe-cv-leaks)."""
import json, sys
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
sys.path.insert(0, ".")
from steer.manifold import horizon_means
from steer.fitting import cross_validated_t, log10_days
ART = "/home/Jared/SPAR/results/qwen8b_quick_20261125/artifacts"
rows = [json.loads(l) for l in open(f"{ART}/fits/default/L24_label/fit_uids.jsonl")]
G = [r["horizon_grid_value"] for r in rows]; T = np.array([log10_days(g) for g in G])
REG = np.array([r["regime"] for r in rows]); rng = np.random.default_rng(0)
def eig(X, t, g):
    _, _, m, _ = horizon_means(X, t, g); return np.linalg.svd(m - m.mean(0), compute_uv=False) ** 2
for site in ["label", "prelabel", "prompt_end", "think_end"]:
    XA = np.load(f"{ART}/activations/L24_{site}.npy")[[r["row"] for r in rows]].astype(np.float64)
    for subset in ["all", "no_none"]:
        keep = np.ones(len(rows), bool) if subset == "all" else REG != "none"
        X, t, g = XA[keep], T[keep], [x for x, k in zip(G, keep) if k]
        lam = eig(X, t, g)
        nul = np.percentile([eig(X, t, [g[i] for i in rng.permutation(len(g))]) for _ in range(50)], 95, axis=0)
        n_sig = int(np.argmax(lam[:10] <= nul[:10])) if (lam[:10] <= nul[:10]).any() else 10
        hz = sorted(set(g)); hf = {h: i % 5 for i, h in enumerate(hz)}          # interleaved horizon folds
        folds_of = [np.array([hf[x] == i for x in g]) for i in range(5)]
        out = []
        for k in (1, 2, 3, 4, 6, 8):
            th = cross_validated_t(X, t, g, folds_of, k, 0.3)
            out.append(f"k{k} rho {spearmanr(th, t)[0]:+.2f} err {np.median(abs(th - t)):.2f}")
        pred = np.empty(len(X))
        for te in folds_of:
            pred[te] = RidgeCV(alphas=np.logspace(0, 6, 13)).fit(X[~te], t[~te]).predict(X[te])
        print(f"L24 {site:10s} {subset:7s} eig/null95 k1..8: " + " ".join(f"{a/b:.1f}" for a, b in zip(lam[:8], nul[:8]))
              + f" | comps above null: {n_sig}")
        print("    held-out horizons: " + "; ".join(out) + f"; ridge rho {spearmanr(pred, t)[0]:+.2f} err {np.median(abs(pred - t)):.2f}")
