"""Phase A and B summaries (PlatoKeySpec.md §4-5), on CPU after `just box=plato sync`.

    python -m plato.analyze /home/Jared/SPAR/results/plato/plato [--reference Qwen3-8B] [--a3-nulls 100] [--skip-a3] [--device cuda]

Writes analysis.json next to the inputs and prints the tables.
  A1  held-out R² of a log-horizon probe (whole horizons held out) per model and depth, at the horizon token and at
      pre-label; and the S-fit probe applied to the implied rows (Spearman with the implied horizon).
  A2  RSA between models: Spearman of the 48 x 48 distances of per-horizon mean states, each model at its best
      pre-label depth; null from permuted horizon labels. Since 2026-12-05 (§10.1) also a within-unit-word null, each
      model's RSA with |Δ log h| and with unit membership, and a partial test of structure beyond both (see a2).
  A3  zero-shot decoding: each model's pre-label states mapped into the reference model by a key fit on generic
      anchors only, read by the reference's own probe. Null: random keys. Ceiling (not zero-shot): a key fit on the
      models' paired S states of half the horizons, scored on the other half. Two keys: "text" (raw-text word ends,
      the anchor set run 2's fact swap chose) and "chat" (§9: chat anchors, chosen by held-out answer-slot retrieval).
  B   per steering folder (steer_<recipient>_<key>, or the run-2 folder `steer`): the key's choice; B1 swap shifts
      with sign tests against the controls; B2-B4 dose-response slopes of the mapped direction against the
      random-direction nulls, as fractions of the recipient's own regime contrast.
"""

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import binomtest, rankdata, spearmanr

from plato.extract import CHAT_FRACS, FRACS
from plato.probe import fit_probe, heldout_r2
from plato import inputs
from plato import keys as chat_keys
from plato.rotation import fit_key, map_states
from plato.steer import anchor_rows

LAST, KEY = 2, 0


class ArrayCache:
    """Arrays read from .npz files on first use, the most recently used kept up to `budget` bytes. Run 3's 16 models
    hold 36 GB of states, more than a laptop's memory, while each step needs only one or two models at a time."""

    def __init__(self, budget):
        self.budget, self.arrays = budget, OrderedDict()

    def get(self, path, name):
        key = (path, name)
        if key in self.arrays:
            self.arrays.move_to_end(key)
        else:
            with np.load(path) as z:
                self.arrays[key] = z[name]
            while sum(a.nbytes for a in self.arrays.values()) > self.budget and len(self.arrays) > 1:
                self.arrays.popitem(last=False)
        return self.arrays[key]


class LazyNpz:
    """One .npz file of a model, read array by array through the shared cache."""

    def __init__(self, path, cache):
        self.path, self.cache = path, cache
        with np.load(path) as z:
            self.names = set(z.files)

    def __getitem__(self, name):
        return self.cache.get(self.path, name)

    def __contains__(self, name):
        return name in self.names


def load_models(root, cache_bytes=3 * 2 ** 30):
    cache, models = ArrayCache(cache_bytes), {}
    for d in sorted(p for p in root.iterdir() if (p / "meta.json").exists() and (p / "S.npz").exists()):
        models[d.name] = {"meta": json.loads((d / "meta.json").read_text()),
                          **{p.stem: LazyNpz(p, cache) for p in d.glob("*.npz")}}
    return models


def a1(models):
    out = {}
    for name, m in models.items():
        log_h = m["S"]["log_h"]
        out[name] = {pos: [float(heldout_r2(m["S"]["states"][:, li, p], log_h)) for li in range(len(FRACS))]
                     for pos, p in (("last", LAST), ("key", KEY))}
        best = int(np.argmax(out[name]["last"]))
        implied = m["I"]["log_h"]
        rows = np.isfinite(implied) & (np.char.find(m["I"]["ids"].astype(str), "_implied") >= 0)
        mean, probe = fit_probe(m["S"]["states"][:, best, LAST], log_h)
        pred = probe.predict(m["I"]["states"][rows, best, LAST].astype(np.float64) - mean)
        out[name]["best_frac"] = FRACS[best]
        out[name]["implied_rho"] = float(spearmanr(pred, implied[rows])[0])
        out[name]["implied_n"] = int(rows.sum())
        print(f"A1 {name:24s} best pre-label R² {max(out[name]['last']):.2f} at {FRACS[best]}, "
              f"key-token best {max(out[name]['key']):.2f}; implied rows rho {out[name]['implied_rho']:.2f}")
    return out


def centroids(m, li, pos=LAST):
    log_h = np.round(m["S"]["log_h"], 6)
    grid = np.unique(log_h)
    x = m["S"]["states"][:, li, pos].astype(np.float64)
    return np.stack([x[log_h == h].mean(0) for h in grid])


def grid_units(grid):
    """The unit word ("second", ..., "year") each horizon of the grid (rounded log10 h) is written with in the bank.
    Every horizon in the bank has exactly one rendering (e.g. "3 months", never "12 weeks")."""
    units = {}
    for it in inputs.horizon_items():
        if it["set"] == "S":
            units.setdefault(round(it["log_h"], 6), set()).add(it["phrase"].split()[-1].rstrip("s"))
    assert all(len(units[h]) == 1 for h in grid), "a horizon written with two unit words"
    return np.array([units[h].pop() for h in grid])


def within_unit_permutation(units, rng):
    """A permutation of the items that moves each item only among items with the same unit word."""
    perm = np.arange(len(units))
    for u in np.unique(units):
        rows = np.flatnonzero(units == u)
        perm[rows] = rng.permutation(rows)
    return perm


def permuted_condensed(square, perm):
    """pdist of the permuted centroids, from their square distance matrix (the same numbers, without recomputing)."""
    return squareform(square[np.ix_(perm, perm)], checks=False)


def pvalue(observed, null):
    return float((1 + np.sum(np.asarray(null) >= observed)) / (1 + len(null)))


# The partial test (A2, PlatoKeySpec.md §10.1). Two models compared on the same prompts share more than horizon
# geometry: both read out log h, both may cluster by unit word, both see each horizon's particular prompts (whose
# content ends up in the centroids), and the number of prompts per horizon (3-18, so each centroid's noise) is the
# same in both. Planted checks (2026-12-05, 100 seeds of two models sharing only a log-h code, unit offsets and
# per-prompt content): a rank-regression partial Spearman on plain centroid distances passed with partial rho 0.3-0.5;
# split-half distances on the same prompts passed 50% of seeds at p < 0.01. What is left, and calibrated (4% of seeds at
# p < 0.05), is the design below.
GROUPS = 4                     # each horizon's prompts, round robin in bank order: model a uses two, model b the others


def nuisance_basis(grid, units):
    """Orthonormal basis [k, 10] of what is removed from each model's centroids: a cubic in log10 h (any smooth log-h
    code, curved ones included) and one indicator per unit word (any unit-word offset)."""
    x = (grid - grid.mean()) / grid.std()
    dummies = (units[:, None] == np.unique(units)[None]).astype(float)
    return np.linalg.qr(np.column_stack([dummies, x, x ** 2, x ** 3]))[0]


class PartialDesign:
    """Averaging matrices of the GROUPS prompt groups of every horizon with at least GROUPS prompts, with the nuisance
    basis already removed, so a model's residual group centroids are averager @ states and every distance follows
    from the model's prompt Gram matrix (n x n), whatever its width."""

    def __init__(self, log_h):
        log_h = np.round(log_h, 6)
        grid, counts = np.unique(log_h, return_counts=True)
        self.grid = grid[counts >= GROUPS]
        self.units = grid_units(self.grid)
        self.row_units = grid_units(grid)[np.searchsorted(grid, log_h)]
        basis = nuisance_basis(self.grid, self.units)
        self.averagers, self.sizes = [], []
        for g in range(GROUPS):
            avg = np.zeros((len(self.grid), len(log_h)))
            for i, h in enumerate(self.grid):
                rows = np.flatnonzero(log_h == h)[g::GROUPS]
                avg[i, rows] = 1 / len(rows)
            self.sizes.append(np.array([np.count_nonzero(row) for row in avg]))
            self.averagers.append(avg - basis @ (basis.T @ avg))

    def distances(self, gram, g1, g2):
        """Cross-validated squared distances (condensed) between residual centroids, from groups g1 and g2:
        (r1_i - r1_j) . (r2_i - r2_j). The noise of independent groups adds nothing in expectation; dividing by the
        noise's standard deviation for isotropic noise, sqrt((1/n1_i + 1/n1_j)(1/n2_i + 1/n2_j)), evens out the
        horizons' different numbers of prompts."""
        cross = self.averagers[g1] @ gram @ self.averagers[g2].T
        d = np.diag(cross)[:, None] + np.diag(cross)[None] - cross - cross.T
        n1, n2 = 1 / self.sizes[g1], 1 / self.sizes[g2]
        return squareform(d / np.sqrt((n1[:, None] + n1[None]) * (n2[:, None] + n2[None])), checks=False)

    def statistic(self, gram_a, gram_b):
        """Mean Spearman of model a's distances from groups (0, 1) with model b's from groups (2, 3), and the swap:
        the two models never share a prompt."""
        return float(np.mean([spearmanr(self.distances(gram_a, 0, 1), self.distances(gram_b, 2, 3))[0],
                              spearmanr(self.distances(gram_a, 2, 3), self.distances(gram_b, 0, 1))[0]]))


def prompt_gram(m, li, pos=LAST):
    x = m["S"]["states"][:, li, pos].astype(np.float64)
    return x @ x.T


def a2(models, best, rng, n_perm=1000, unit_rng=None):
    """RSA between every model pair, with three tests (PlatoKeySpec.md §10.1):
      rho, null99, p      Spearman of the two centroid distance matrices; null: model b's horizon labels permuted
                          freely (run 3's test). Any two models that both read out log h share the |Δ log h| structure
                          and pass it.
      *_within_unit       the same rho against label permutations only among horizons with the same unit word.
      partial_*           PartialDesign.statistic: Spearman of the two models' distances after a cubic in log h and
                          the unit words are removed from each model's centroids, on disjoint prompts. Null: model b's
                          prompt states shuffled among prompts with the same unit word. Passing it means shared
                          horizon-by-horizon structure that is neither a smooth function of log h, nor a unit-word
                          offset, nor the content of shared prompts.
    Per model (`models`): Spearman of the centroid distances with two reference matrices, |Δ log10 h| and
    different-unit (rsa_unit > 0: same-unit horizons sit closer). The new nulls draw from their own generator, so run
    3's null and everything after A2 keep their draws."""
    unit_rng = np.random.default_rng(1) if unit_rng is None else unit_rng
    names = list(models)
    log_h = models[names[0]]["S"]["log_h"]
    assert all((models[n]["S"]["ids"] == models[names[0]]["S"]["ids"]).all() for n in names)
    grid = np.unique(np.round(log_h, 6))
    k, units = len(grid), grid_units(grid)
    design = PartialDesign(log_h)
    dist = {n: pdist(centroids(models[n], FRACS.index(best[n]))) for n in names}
    ref_logh, ref_unit = pdist(grid[:, None]), pdist(units[:, None], lambda u, v: float(u[0] != v[0]))
    out = {"models": {n: {"rsa_logh": float(spearmanr(dist[n], ref_logh)[0]),
                          "rsa_unit": float(spearmanr(dist[n], ref_unit)[0])} for n in names},
           "units": {str(u): int(c) for u, c in zip(*np.unique(units, return_counts=True))},
           "partial_horizons": len(design.grid)}
    for n in names:
        print(f"A2 {n:24s} RSA with |Δ log h| {out['models'][n]['rsa_logh']:.2f}, "
              f"with different-unit {out['models'][n]['rsa_unit']:.2f}")
    for i, a in enumerate(names):
        gram_a = prompt_gram(models[a], FRACS.index(best[a]))
        for b in names[i + 1:]:
            rho = spearmanr(dist[a], dist[b])[0]
            square_b = squareform(dist[b])
            null = [spearmanr(dist[a], permuted_condensed(square_b, rng.permutation(k)))[0] for _ in range(n_perm)]
            unit_null = [spearmanr(dist[a], permuted_condensed(square_b, within_unit_permutation(units, unit_rng)))[0]
                         for _ in range(n_perm)]
            gram_b = prompt_gram(models[b], FRACS.index(best[b]))
            partial = design.statistic(gram_a, gram_b)
            partial_null = [design.statistic(gram_a, shuffled_gram(gram_b, design, unit_rng))
                            for _ in range(n_perm)]
            pair = out[f"{a}|{b}"] = {
                "rho": float(rho), "null99": float(np.percentile(null, 99)), "p": pvalue(rho, null),
                "null99_within_unit": float(np.percentile(unit_null, 99)), "p_within_unit": pvalue(rho, unit_null),
                "partial_rho": partial, "partial_null99": float(np.percentile(partial_null, 99)),
                "partial_p": pvalue(partial, partial_null)}
            print(f"A2 {a:24s} {b:24s} rho {rho:.2f} (null 99th {pair['null99']:.2f}, within-unit "
                  f"{pair['null99_within_unit']:.2f}); partial {partial:.2f} (null 99th "
                  f"{pair['partial_null99']:.2f}, p {pair['partial_p']:.3f})", flush=True)
    return out


def shuffled_gram(gram, design, rng):
    """Model b's prompt Gram matrix with its prompt states shuffled among prompts with the same unit word."""
    perm = within_unit_permutation(design.row_units, rng)
    return gram[np.ix_(perm, perm)]


def a2_summary(res):
    """Median and range over the model pairs of each A2 number, and how many pairs pass each test (p < 0.01)."""
    pairs = [v for key, v in res.items() if "|" in key]
    summary = {"n_pairs": len(pairs)}
    for name in ("rho", "null99", "null99_within_unit", "partial_rho", "partial_null99", "partial_p"):
        x = np.array([p[name] for p in pairs])
        summary[name] = {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}
    for name in ("rsa_logh", "rsa_unit"):
        x = np.array([m[name] for m in res["models"].values()])
        summary[name] = {"median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}
    summary["pass_free_null"] = sum(p["rho"] > p["null99"] for p in pairs)
    summary["pass_within_unit_null"] = sum(p["rho"] > p["null99_within_unit"] for p in pairs)
    summary["pass_partial"] = sum(p["partial_p"] < 0.01 for p in pairs)
    for name, s in summary.items():
        print(f"A2 summary {name}: " + (f"median {s['median']:.3f} [{s['min']:.3f}, {s['max']:.3f}]"
                                        if isinstance(s, dict) else str(s)))
    return summary


def decode(probe, mean, x):
    return probe.predict(x - mean)


def random_key_rhos(x, log_h, rng, n):
    """A3's null: Spearman of the reference probe's reading of x through n random keys, computed without drawing keys.
    Through a key, the probe's reading is scale * (x - mu_a) @ R @ w + constant, so its rank order is that of x @ (R w);
    for a Haar-random R (plato.rotation.random_key), R w points in a uniformly random direction of x's space, as does a
    Gaussian u. Same distribution, a matrix-vector product instead of a d x d QR (2 s each on a laptop CPU)."""
    projections = np.asarray(x, np.float64) @ rng.normal(size=(x.shape[1], n))
    return [spearmanr(projections[:, j], log_h)[0] for j in range(n)]


def a3(models, reference, frac, key_kind, rng, n_null, device="cpu"):
    ref = models[reference]
    li = FRACS.index(frac)
    log_h = ref["S"]["log_h"]
    mean, probe = fit_probe(ref["S"]["states"][:, li, LAST], log_h)
    out = {"frac": frac, "key": key_kind}
    for name, m in models.items():
        if name == reference or (key_kind == "chat" and ("chat" not in m or "chat" not in ref)):
            continue
        x = m["S"]["states"][:, li, LAST].astype(np.float64)
        assert (m["S"]["ids"] == ref["S"]["ids"]).all()
        if key_kind == "chat":
            chosen = chat_keys.choose(m, ref, frac, "last", device)
            key, n_anchors, choice = chosen["key"], chosen["choice"]["n_train"], chosen["choice"]
        else:
            za, zb = anchor_rows(m, ref, key_kind, li)
            key, n_anchors, choice = fit_key(za, zb, device), len(za), None
        score = lambda k, rows=slice(None): spearmanr(decode(probe, mean, map_states(k, x[rows])), log_h[rows])[0]
        rho = score(key)
        null = random_key_rhos(x, log_h, rng, n_null)
        mae = float(np.mean(np.abs(decode(probe, mean, map_states(key, x)) - log_h)))
        # Ceiling: key fit on paired horizon states of even-ranked horizons, scored on the odd-ranked ones.
        grid = np.unique(np.round(log_h, 6))
        fit_rows = np.isin(np.round(log_h, 6), grid[::2])
        ceiling_key = fit_key(x[fit_rows], ref["S"]["states"][fit_rows, li, LAST], device)
        ceiling = score(ceiling_key, ~fit_rows)
        heldout_zero_shot = score(key, ~fit_rows)
        out[name] = {"rho": float(rho), "mae_decades": mae, "null_max": float(np.max(null)),
                     "p": float((1 + np.sum(np.array(null) >= rho)) / (1 + n_null)), "n_anchors": n_anchors,
                     "choice": choice,
                     "ceiling_rho_heldout": float(ceiling), "zero_shot_rho_same_rows": float(heldout_zero_shot)}
        print(f"A3 {key_kind:4s} {name:24s} -> {reference}: rho {rho:.2f} (random keys max {np.max(null):.2f}), MAE {mae:.2f} dec; "
              f"held-out half: zero-shot {heldout_zero_shot:.2f} vs horizon-fit ceiling {ceiling:.2f}")
    return out


def slope(alphas, mean_effects):
    """Least-squares slope through the origin of the mean effect on the dose."""
    return float(np.sum(alphas * mean_effects) / np.sum(alphas ** 2))


def b1_key_null(b1, null, rec):
    """Run 5 (PlatoKeySpec.md §11): the mapped key's mean donor-signed B1 shift ranked among K random and K shuffled
    keys' on the same items (pass: p < 0.01 for both families), and whether the mapped swap moves the answer: its
    shift averaged within each horizon, positive in more horizons than chance (one-sided sign test)."""
    rows = {i: n for n, i in enumerate(b1["ids"])}
    keep = np.array([rows[i] for i in null["ids"]], dtype=int)
    arms = list(b1["arms"])
    signed = b1["effects"][keep] * b1["donor_sign"][keep, None]
    mapped = signed[:, arms.index("mapped")]
    null_means = (null["effects"] * null["donor_sign"][:, None]).mean(0)
    out = {"n": len(keep), "mapped": float(mapped.mean()),
           "self_swap": float(signed[:, arms.index("self_swap")].mean())}
    for family in ("random", "shuffled"):
        x = null_means[null["family"] == family]
        out[family] = {"k": len(x), "p": pvalue(mapped.mean(), x), "mean": float(x.mean()),
                       "null99": float(np.percentile(x, 99)), "effect": float(mapped.mean() - np.median(x))}
    out["passes"] = bool(out["random"]["p"] < 0.01 and out["shuffled"]["p"] < 0.01)
    log_h = dict(zip(rec["S"]["ids"], np.round(rec["S"]["log_h"], 6)))
    horizon = np.array([log_h[i] for i in null["ids"]])
    per_horizon = np.array([mapped[horizon == h].mean() for h in np.unique(horizon)])
    test = binomtest(int(np.sum(per_horizon > 0)), int(np.sum(per_horizon != 0)), alternative="greater")
    out["moves"] = {"horizons_positive": int(np.sum(per_horizon > 0)), "horizons": len(per_horizon),
                    "p": float(test.pvalue)}
    print(f"B1 key null: mapped {out['mapped']:.2f} (n {out['n']}); random keys mean {out['random']['mean']:.2f}, "
          f"99th {out['random']['null99']:.2f}, p {out['random']['p']:.3f}; shuffled keys mean "
          f"{out['shuffled']['mean']:.2f}, 99th {out['shuffled']['null99']:.2f}, p {out['shuffled']['p']:.3f}; "
          f"passes {out['passes']}; moves the answer in {out['moves']['horizons_positive']}/{out['moves']['horizons']} "
          f"horizons (p {out['moves']['p']:.1e})")
    return out


def b(steer_dir, rec):
    out = {"direction": json.loads((steer_dir / "direction.json").read_text())}
    log_h, lo = rec["S"]["log_h"], rec["S"]["logodds"]
    contrast = float(lo[log_h >= np.median(log_h)].mean() - lo[log_h < np.median(log_h)].mean())
    out["regime_contrast"] = contrast
    print(f"B  recipient's own long-minus-short log-odds contrast {contrast:.2f}")
    if (steer_dir / "fact_swap.json").exists():
        fs = out["fact_swap"] = json.loads((steer_dir / "fact_swap.json").read_text())
        print(f"B  fact swap: chose {fs['anchor_set']} at {fs['key_frac']}; controls {fs['controls_at_choice']}")
        for row in fs["table"]:
            print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    if (steer_dir / "chat_key.json").exists():
        ck = out["chat_key"] = json.loads((steer_dir / "chat_key.json").read_text())
        print(f"B  chat key for B1: {ck['b1']}")
    if not (steer_dir / "B1.npz").exists():
        return out

    b1 = np.load(steer_dir / "B1.npz")
    arms = list(b1["arms"])
    signed = b1["effects"] * b1["donor_sign"][:, None]
    out["B1"] = {"n": len(signed), "mean_signed_shift": dict(zip(arms, map(float, signed.mean(0))))}
    for control in ("random_key", "shuffled_key"):
        diff = signed[:, arms.index("mapped")] - signed[:, arms.index(control)]
        test = binomtest(int(np.sum(diff > 0)), int(np.sum(diff != 0)), alternative="greater")
        out["B1"][f"sign_p_vs_{control}"] = float(test.pvalue)
    out["B1"]["fraction_of_self_swap"] = float(signed[:, arms.index("mapped")].mean() / signed[:, arms.index("self_swap")].mean())
    print(f"B1 {out['B1']}")
    if (steer_dir / "B1_null.npz").exists():
        out["B1_key_null"] = b1_key_null(b1, np.load(steer_dir / "B1_null.npz"), rec)

    for path in sorted(steer_dir.glob("B[234]_frac*.npz")):
        z = np.load(path)
        effects, alphas = z["effects"], z["alphas"]           # [items, alphas, vectors]
        if not len(effects):
            continue
        slopes = np.array([slope(alphas, effects[:, :, v].mean(0)) for v in range(effects.shape[2])])
        mapped, own, nulls = slopes[0], slopes[1], slopes[2:]
        res = {"n": len(effects), "layer": int(z["layer"]), "slope_mapped": float(mapped), "slope_own": float(own),
               "null_slopes": nulls.tolist(), "p_rank": float((1 + np.sum(nulls >= mapped)) / (1 + len(nulls))),
               "mapped_at_max_dose_vs_contrast": float(effects[:, -1, 0].mean() / contrast),
               "own_at_max_dose_vs_contrast": float(effects[:, -1, 1].mean() / contrast),
               "mean_effect_by_dose": {"mapped": effects[:, :, 0].mean(0).tolist(), "own": effects[:, :, 1].mean(0).tolist(),
                                       "null_abs_mean": np.abs(effects[:, :, 2:].mean(0)).mean(1).tolist()}}
        if path.name.startswith("B3"):
            ids = z["ids"].astype(str)
            index = {i: n for n, i in enumerate(rec["I"]["ids"])}
            lh = np.array([rec["I"]["log_h"][index[i]] for i in ids])
            for rendering in ("implied", "explicit"):
                rows = np.isfinite(lh) & (np.char.find(ids, f"_{rendering}") >= 0)
                res[f"base_tracks_{rendering}_rho"] = float(spearmanr(z["base"][rows], lh[rows])[0])
        out[path.stem] = res
        print(f"{path.stem}: n {res['n']}, layer {res['layer']}, slope mapped {mapped:+.3f} own {own:+.3f}, "
              f"nulls [{nulls.min():+.3f}, {nulls.max():+.3f}], p {res['p_rank']:.3f}; at dose {alphas[-1]:+g}: "
              f"mapped {res['mapped_at_max_dose_vs_contrast']:+.2f}, own {res['own_at_max_dose_vs_contrast']:+.2f} of the contrast")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--reference", default="Qwen3-8B")
    ap.add_argument("--recipient", default="gemma-4-31B-it")
    ap.add_argument("--a3-nulls", type=int, default=100)
    ap.add_argument("--skip-a3", action="store_true", help="A1, A2 and B only (run 4's box analysis, §10)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    root = Path(args.root)
    rng = np.random.default_rng(0)
    models = load_models(root)
    print("models:", list(models), flush=True)
    result = {"A1": a1(models)}
    best = {n: result["A1"][n]["best_frac"] for n in models}
    result["A2"] = a2(models, best, rng)
    result["A2_summary"] = a2_summary(result["A2"])
    result["B"] = {}                                   # before A3, whose random keys take hours on a CPU
    for steer_dir in sorted(p for p in root.glob("steer*") if (p / "direction.json").exists()):
        run = json.loads((steer_dir / "run.json").read_text()) if (steer_dir / "run.json").exists() \
            else {"recipient": args.recipient}
        print(f"== {steer_dir.name}", flush=True)
        result["B"][steer_dir.name] = b(steer_dir, models[run["recipient"]])
    # Both keys at the reference's best pre-label depth among those the chat anchors were kept at (Qwen3-8B: 0.55,
    # also its best overall in run 2).
    if not args.skip_a3:
        ref_r2 = dict(zip(FRACS, result["A1"][args.reference]["last"]))
        a3_frac = max(CHAT_FRACS, key=ref_r2.get)
        result["A3"] = a3(models, args.reference, a3_frac, "text", rng, args.a3_nulls, args.device)
        result["A3_chat"] = a3(models, args.reference, a3_frac, "chat", rng, args.a3_nulls, args.device)
    (root / "analysis.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {root / 'analysis.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
