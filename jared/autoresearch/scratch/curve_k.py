"""Curve dimensionality check on saved activations: for k = 1..10, the means' variance explained against a
shuffled-horizon null, and held-out t-hat (same 5 folds as fit.py), all prompts and without `none`."""
import json, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, ".")
from steer.manifold import fit_manifold, horizon_means
from steer.fitting import cross_validated_t

ART = "/home/Jared/SPAR/results/qwen8b_quick_20261125/artifacts"
rows = [json.loads(l) for l in open(f"{ART}/fits/default/L24_label/fit_uids.jsonl")]
recs = {r["uid"]: r for r in (json.loads(l) for l in open("../prompt_bank/data/t0_s0/prompts.jsonl"))}
from steer.fitting import log10_days
def t_of(g): return log10_days(g)
groups_all = [r["horizon_grid_value"] for r in rows]
t_all = np.array([t_of(g) for g in groups_all])
fold = np.array([r["fold"] for r in rows]); regime = np.array([r["regime"] for r in rows])
rng = np.random.default_rng(0)
for site in ["label", "prelabel", "prompt_end", "think_end"]:
    X_all = np.load(f"{ART}/activations/L24_{site}.npy")[[r["row"] for r in rows]].astype(np.float64)
    for subset in ["all", "no_none"]:
        keep = np.ones(len(rows), bool) if subset == "all" else regime != "none"
        X, t, groups, f = X_all[keep], t_all[keep], [g for g, k in zip(groups_all, keep) if k], fold[keep]
        _, _, means, _ = horizon_means(X, t, groups)
        s = np.linalg.svd(means - means.mean(0), compute_uv=False) ** 2; ev = np.cumsum(s) / s.sum()
        null = []
        for _ in range(20):
            perm = rng.permutation(len(groups)); _, _, mn, _ = horizon_means(X, t[perm], [groups[i] for i in perm])
            sn = np.linalg.svd(mn - mn.mean(0), compute_uv=False) ** 2; null.append(np.cumsum(sn) / sn.sum())
        null = np.percentile(null, 95, axis=0)
        folds_of = [f == i for i in range(5)]
        print(f"\n== L24 {site} {subset}: {len(set(groups))} horizon means, {len(X)} prompts")
        print(" k  cumvar  null95  heldout_rho  heldout_med|err|")
        for k in range(1, 11):
            th = cross_validated_t(X, t, groups, folds_of, k, 0.3)
            print(f"{k:2d}  {ev[k-1]:.3f}   {null[k-1]:.3f}   {spearmanr(th, t)[0]:+.2f}        {np.median(abs(th - t)):.2f}")
        # linear readout for comparison: ridge on t, same folds
        from sklearn.linear_model import RidgeCV
        pred = np.empty(len(X))
        for te in folds_of:
            m = RidgeCV(alphas=np.logspace(0, 6, 13)).fit(X[~te], t[~te]); pred[te] = m.predict(X[te])
        print(f"ridge probe: heldout rho {spearmanr(pred, t)[0]:+.2f}, med|err| {np.median(abs(pred - t)):.2f}")
