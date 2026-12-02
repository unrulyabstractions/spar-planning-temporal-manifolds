"""Readouts of SPEC.md §5 from the box results (CPU). Prints tables and writes analysis.json.

    ~/miniconda3/envs/mp/bin/python analyze.py ~/SPAR/results/cd/cd
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
N_BOOT = 2000
SEED = 0
BIN = 0.25           # decades, for the binned smooths
MIN_TEXT_EFFECT = 0.5  # logits; pairs whose text change moves y less are not used for fractions


def load(results: Path):
    bank = [json.loads(line) for line in open(HERE / "bank.jsonl")]
    A = [json.loads(line) for line in open(results / "A_rows.jsonl")]
    for r, a in zip(bank, A):
        assert r["uid"] == a["uid"]
        r["y"], r["mass"] = a["y"], a["mass"]
    return bank


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 else float("nan")


def boot_mean_ci(v, rng):
    v = np.asarray(v, float)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(means, q)), 3) for q in (2.5, 97.5)]


def binned_r2(x, y, groups):
    """Share of y's within-group variance explained by a function of x (one value per bin of BIN decades), fitted
    jointly with one offset per group (least squares on one-hot columns)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g_names, g_idx = np.unique(np.asarray(groups), return_inverse=True)
    b_names, b_idx = np.unique(np.round(x / BIN).astype(int), return_inverse=True)
    X = np.zeros((len(y), len(g_names) + len(b_names)))
    X[np.arange(len(y)), g_idx] = 1
    X[np.arange(len(y)), len(g_names) + b_idx] = 1
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    within = y - np.array([y[g_idx == k].mean() for k in range(len(g_names))])[g_idx]
    return float(1 - (resid ** 2).sum() / (within ** 2).sum())


def switch_point(t, y):
    """Best single step: the split between consecutive t values that minimises the squared error of a two-level fit;
    returns the midpoint of that split, or nan if the two levels differ by under 1 logit."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    order = np.argsort(t)
    t, y = t[order], y[order]
    best, where = np.inf, float("nan")
    for i in range(1, len(t)):
        a, b = y[:i], y[i:]
        sse = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if sse < best and abs(b.mean() - a.mean()) >= 1.0:
            best, where = sse, (t[i - 1] + t[i]) / 2
    return float(where)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), 0
    return float(np.polyfit(x[ok], y[ok], 1)[0]), int(ok.sum())


# ---- A: behaviour ----

def behaviour(bank) -> dict:
    out = {}
    kinds = defaultdict(list)
    for r in bank:
        kinds[r["kind"]].append(r)
    out["label_mass"] = {k: round(float(np.mean([r["mass"] for r in v])), 3) for k, v in kinds.items()}
    out["P_far_by_regime_bases"] = {}
    for reg in ("none", "near_only", "both"):
        v = [r["y"] for r in kinds["base"] if r["meta"]["regime"] == reg]
        out["P_far_by_regime_bases"][reg] = {"n": len(v), "mean_y": round(float(np.mean(v)), 2),
                                            "share_far": round(float(np.mean(np.array(v) > 0)), 2)}
    hs = kinds["h_sweep"]
    th = [r["meta"]["t_h"] for r in hs]
    tf = [r["meta"]["t_far"] for r in hs]
    y = [r["y"] for r in hs]
    g = [r["meta"]["base"] for r in hs]
    out["h_sweep_text"] = {
        "rho_y_t_h": round(rho(th, y), 3),
        "r2_by_t_h": round(binned_r2(th, y, g), 3),
        "r2_by_t_h_minus_t_far": round(binned_r2(np.array(th) - np.array(tf), y, g), 3),
        "r2_by_t_h_minus_t_near": round(binned_r2(np.array(th) - np.array([r["meta"]["t_near"] for r in hs]), y, g),
                                        3),
    }
    sw = per_base_switch([(r["meta"]["base"], r["meta"]["t_h"], r["y"]) for r in hs])
    base_meta = {r["uid"]: r["meta"] for r in kinds["base"]}
    out["h_sweep_text"]["switch"] = switch_summary(sw, base_meta)
    out["h_sweep_text"]["mean_curve_by_far"] = mean_curves(hs, "t_h")
    fs = kinds["far_sweep"]
    out["far_sweep_text"] = {"rho_y_t_far": round(rho([r["meta"]["t_far"] for r in fs], [r["y"] for r in fs]), 3),
                             "r2_by_t_far": round(binned_r2([r["meta"]["t_far"] for r in fs], [r["y"] for r in fs],
                                                            [r["meta"]["base"] for r in fs]), 3),
                             "r2_by_t_h_minus_t_far": round(binned_r2(
                                 [r["meta"]["t_h"] - r["meta"]["t_far"] for r in fs], [r["y"] for r in fs],
                                 [r["meta"]["base"] for r in fs]), 3)}
    sw_f = per_base_switch([(r["meta"]["base"], r["meta"]["t_far"], r["y"]) for r in fs])
    out["far_sweep_text"]["switch_vs_t_h"] = dict(zip(("slope", "n"), slope(
        [base_meta[b]["t_h"] for b in sw_f], [sw_f[b] for b in sw_f])))
    nh = kinds["no_horizon"]
    out["no_horizon"] = {"n": len(nh), "mean_y": round(float(np.mean([r["y"] for r in nh])), 2),
                         "share_far": round(float(np.mean([r["y"] > 0 for r in nh])), 2)}
    per = kinds["persona"]
    out["persona"] = {"n": len(per), "mean_y": round(float(np.mean([r["y"] for r in per])), 2),
                      "share_far": round(float(np.mean([r["y"] > 0 for r in per])), 2),
                      "rho_y_scale": round(rho([r["meta"]["scale"] for r in per], [r["y"] for r in per]), 3)}
    for cls in sorted({r["meta"]["cls"] for r in per}):
        v = [r for r in per if r["meta"]["cls"] == cls]
        out["persona"][f"rho_y_scale_{cls}"] = round(rho([r["meta"]["scale"] for r in v], [r["y"] for r in v]), 3)
    pf = kinds["persona"] + kinds["persona_far"]
    sw_p = per_base_switch([(r["meta"]["scaffold"], r["meta"]["t_far"], r["y"]) for r in pf])
    scale = {r["meta"]["scaffold"]: r["meta"]["scale"] for r in per}
    out["persona_far_text"] = {
        "rho_y_t_far": round(rho([r["meta"]["t_far"] for r in pf], [r["y"] for r in pf]), 3),
        "n_switching": int(np.isfinite(list(sw_p.values())).sum()) if sw_p else 0,
        "rho_switch_scale": round(rho([scale[s] for s in sw_p], [sw_p[s] for s in sw_p]), 3) if sw_p else None,
        "rho_mean_y_scale": round(rho(*zip(*[(scale[s], np.mean([r["y"] for r in pf if r["meta"]["scaffold"] == s]))
                                             for s in scale])), 3)}
    return out


def per_base_switch(triples):
    by = defaultdict(list)
    for b, t, y in triples:
        by[b].append((t, y))
    return {b: switch_point(*zip(*v)) for b, v in by.items()}


def switch_summary(sw, base_meta) -> dict:
    bs = list(sw)
    s, n = slope([base_meta[b]["t_far"] for b in bs], [sw[b] for b in bs])
    offs = [sw[b] - base_meta[b]["t_far"] for b in bs if np.isfinite(sw[b])]
    return {"n_switching": n, "of": len(bs), "slope_on_t_far": round(s, 3),
            "median_switch_minus_t_far": round(float(np.median(offs)), 3) if offs else None}


def mean_curves(rows, tkey) -> dict:
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["meta"]["far_delay"]][round(r["meta"][tkey], 2)].append(r["y"])
    return {f: {t: round(float(np.mean(v)), 2) for t, v in sorted(d.items())} for f, d in by.items()}


# ---- B: curve sweeps ----

def sweeps(bank, results: Path) -> dict:
    meta = {r["uid"]: r["meta"] for r in bank}
    base_y = {r["uid"]: r["y"] for r in bank}
    B = [json.loads(line) for line in open(results / "B.jsonl")]
    out = {}
    by = defaultdict(list)
    for b in B:
        by[(b["exp"], b["layer"])].append(b)
    for (exp, L), rows in sorted(by.items()):
        if exp == "grid":
            continue
        is_persona = exp.startswith("persona")
        group = [r["uid"] for r in rows]
        t = np.array([r["t"] for r in rows])
        y = np.array([r["y"] for r in rows])
        res = {"n": len(rows), "rho_y_t": round(rho(t, y), 3)}
        per = defaultdict(list)
        for r in rows:
            per[r["uid"]].append((r["t"], r["y"]))
        ranges = [np.polyfit(*zip(*v), 1)[0] * (max(t) - min(t)) for v in per.values()]
        res["mean_linear_change_over_range"] = round(float(np.mean(ranges)), 2)
        res["mean_y_at_ends"] = [round(float(y[t == t.min()].mean()), 2), round(float(y[t == t.max()].mean()), 2)]
        res["mean_unedited_y"] = round(float(np.mean([base_y[u] for u in per])), 2)
        sw = {u: switch_point(*zip(*v)) for u, v in per.items()}
        if exp == "h_sweep":
            res["switch"] = switch_summary(sw, meta)
            res["r2_by_t"] = round(binned_r2(t, y, group), 3)
            res["r2_by_t_minus_t_far"] = round(binned_r2(t - np.array([meta[u]["t_far"] for u in group]), y, group), 3)
            res["mean_curve_by_far"] = binned_by_far(rows, meta)
        elif exp in ("far_sweep", "near_sweep"):
            s, n = slope([meta[u]["t_h"] for u in sw], [sw[u] for u in sw])
            res["switch_vs_t_h"] = {"slope": round(s, 3), "n": n}
            res["r2_by_t"] = round(binned_r2(t, y, group), 3)
            res["r2_by_t_h_minus_t"] = round(binned_r2(np.array([meta[u]["t_h"] for u in group]) - t, y, group), 3)
        elif is_persona:
            scale = np.array([meta[u]["scale"] for u in sw])
            res["rho_switch_scale"] = round(rho(scale, [sw[u] for u in sw]), 3)
            res["n_switching"] = int(np.isfinite(list(sw.values())).sum())
            res["rho_mean_y_scale"] = round(rho(scale, [np.mean([p[1] for p in per[u]]) for u in sw]), 3)
            for cls in ("persona_user", "persona_system"):
                us = [u for u in per if meta[u]["cls"] == cls]
                if us:
                    res[f"rho_switch_scale_{cls}"] = round(rho([meta[u]["scale"] for u in us], [sw[u] for u in us]), 3)
        out[f"{exp}_L{L}"] = res
    out["grid_L16"] = grid(by.get(("grid", 16), []), meta)
    return out


def binned_by_far(rows, meta) -> dict:
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[meta[r["uid"]]["far_delay"]][round(r["t"], 2)].append(r["y"])
    return {f: {t: round(float(np.mean(v)), 2) for t, v in sorted(d.items())} for f, d in by.items()}


def grid(rows, meta) -> dict:
    """Per base, an 8×8 grid of y over (t_h, t_far) edits. Additive (row + column effects) vs difference (one value
    per diagonal t_h - t_far) fits, each with 15 free values plus the base mean, pooled over bases."""
    if not rows:
        return {}
    by = defaultdict(dict)
    for r in rows:
        by[r["uid"]][(round(r["t"], 4), round(r["t_far"], 4))] = r["y"]
    ths = sorted({k[0] for v in by.values() for k in v})
    tfs = sorted({k[1] for v in by.values() for k in v})
    Y = np.array([[[v[(a, b)] for b in tfs] for a in ths] for v in by.values()])  # [bases, th, tf]
    Yc = Y - Y.mean(axis=(1, 2), keepdims=True)
    total = (Yc ** 2).sum()
    rowe = Yc.mean(axis=2, keepdims=True).mean(axis=0, keepdims=True)
    cole = Yc.mean(axis=1, keepdims=True).mean(axis=0, keepdims=True)
    add_pred = np.broadcast_to(rowe + cole, Yc.shape)
    n = len(ths)
    diag = np.subtract.outer(np.arange(n), np.arange(n))        # i - j: t_h index minus t_far index
    diag_mean = {d: Yc[:, diag == d].mean() for d in range(-n + 1, n)}
    diff_pred = np.broadcast_to(np.vectorize(diag_mean.get)(diag)[None], Yc.shape)
    mean_grid = Y.mean(axis=0)
    return {"n_bases": len(by), "t_h": ths, "t_far": tfs,
            "r2_additive": round(float(1 - ((Yc - add_pred) ** 2).sum() / total), 3),
            "r2_difference": round(float(1 - ((Yc - diff_pred) ** 2).sum() / total), 3),
            "r2_cell_means": round(float(1 - ((Yc - Yc.mean(0, keepdims=True)) ** 2).sum() / total), 3),
            "mean_grid": np.round(mean_grid, 2).tolist()}


# ---- C: pair patches ----

def patches(bank, results: Path) -> dict:
    y = {r["uid"]: r["y"] for r in bank}
    C = [json.loads(line) for line in open(results / "C.jsonl")]
    rng = np.random.default_rng(SEED)
    eff = defaultdict(dict)    # (layer, arm, profile) -> pair -> odd effect
    text = {}
    for c in C:
        p = c["pair"]
        lo, hi = y[f"{p}_lo"], y[f"{p}_hi"]
        text[p] = (hi - lo)
        base = lo if c["dir"] == "up" else hi
        sign = 1 if c["dir"] == "up" else -1
        key = (c["layer"], c["arm"], bool(c.get("profile")))
        eff[key].setdefault(p, 0.0)
        eff[key][p] += sign * (c["y"] - base) / 2           # odd part: (up effect - down effect)/2
    pairs = sorted(p for p in text if abs(text[p]) >= MIN_TEXT_EFFECT)
    out = {"n_pairs": len(text), "n_used": len(pairs),
           "text_odd_mean": round(float(np.mean([text[p] for p in pairs])), 3),
           "text_odd_ci": boot_mean_ci([text[p] for p in pairs], rng)}
    # sign the effects by the text's direction so "same direction as the text" is positive
    sgn = {p: np.sign(text[p]) for p in pairs}
    tmean = np.mean([abs(text[p]) for p in pairs])
    table = {}
    for (L, arm, prof), d in sorted(eff.items()):
        v = np.array([sgn[p] * d[p] for p in pairs if p in d])
        table[f"L{L}_{arm}{'_profile' if prof else ''}"] = {
            "mean": round(float(v.mean()), 3), "ci": boot_mean_ci(v, rng),
            "fraction_of_text": round(float(v.mean() / tmean), 3)}
    for L in sorted({k[0] for k in eff if not k[2]}):
        nulls = np.array([table[f"L{L}_rand{k}"]["mean"] for k in range(100) if f"L{L}_rand{k}" in table])
        for arm in ("curve_src", "curve_snap", "dpc4", "full_last"):
            key = f"L{L}_{arm}"
            if key in table:
                table[key]["random_p"] = round(float((1 + (nulls >= table[key]["mean"]).sum()) / (1 + len(nulls))), 3)
                table[key]["random_median"] = round(float(np.median(nulls)), 3)
                table[key]["random_max"] = round(float(nulls.max()), 3)
    out["arms"] = table
    return out


# ---- D: heads ----

def heads(bank, results: Path, top=15) -> dict:
    f = np.load(results / "D_heads.npz")
    Y, ends = f["y"], f["ends"]        # Y [pairs, dir, posvariant, L, H]; ends [pairs, dir, (base, src)]
    base, src = ends[..., 0], ends[..., 1]
    text = src - base                   # [pairs, dir]
    ok = np.abs(text).min(axis=1) >= MIN_TEXT_EFFECT
    # The unpatched y was run at batch size 1 and the head patches in batches of 64; bf16 kernels differ with the
    # batch shape, which shifts every patched y by about the same amount (layer-0 heads at the answer position
    # alone "move" y by -1% of the text effect each). So the baseline is the median over all heads of the patched y,
    # per pair, direction and position set: nearly every head does nothing.
    batch_base = np.median(Y.reshape(*Y.shape[:3], -1), axis=-1)            # [pairs, dir, posvariant]
    offset = batch_base - base[:, :, None]
    frac = (Y - batch_base[..., None, None]) / text[:, :, None, None, None]
    mean_frac = frac[ok].mean(axis=(0, 1))     # [posvariant, L, H]
    out = {"n_pairs": int(len(Y)), "n_used": int(ok.sum()),
           "batch_offset_logits_median": round(float(np.median(offset)), 3)}
    for v, name in enumerate(("after_horizon", "answer_only")):
        m = mean_frac[v]
        order = np.argsort(-np.abs(m).ravel())[:top]
        out[name] = {"top": [{"layer": int(i // m.shape[1]), "head": int(i % m.shape[1]),
                              "fraction": round(float(m.ravel()[i]), 3)} for i in order],
                     "sum_all": round(float(m.sum()), 3),
                     "sum_top5": round(float(m.ravel()[order[:5]].sum()), 3),
                     "by_layer_sum": np.round(m.sum(axis=1), 3).tolist()}
    att = np.load(results / "D_attn.npz")
    keys = ["horizon_first", "horizon_last", "near_first", "near_last", "far_first", "far_last", "prompt_end",
            "answer"]
    A = np.stack([att[u] for u in att.files]).astype(np.float32)   # [prompts, L, keys, H]
    mean_att = A.mean(0)
    for name in ("after_horizon", "answer_only"):
        for h in out[name]["top"]:
            h["attention"] = {k: round(float(mean_att[h["layer"], j, h["head"]]), 3) for j, k in enumerate(keys)}
    out["frac_array_file"] = "D_frac.npy"
    np.save(results / "D_frac.npy", mean_frac)
    return out


def head_dla_vs_t(results: Path, top_heads) -> dict:
    B = [json.loads(line) for line in open(results / "B.jsonl")]
    f = np.load(results / "B_dla.npz")
    t = np.array([B[i]["t"] for i in f["record_index"]])
    uid = [B[i]["uid"] for i in f["record_index"]]
    dla = f["dla"].astype(np.float32)          # [n, L, H]
    out = {}
    for h in top_heads:
        v = dla[:, h["layer"], h["head"]]
        out[f"L{h['layer']}H{h['head']}"] = {"rho_dla_t": round(rho(t, v), 3),
                                              "r2_within_base": round(binned_r2(t, v, uid), 3),
                                              "mean_at_ends": [round(float(v[t == t.min()].mean()), 3),
                                                               round(float(v[t == t.max()].mean()), 3)]}
    total = dla.sum(axis=(1, 2))
    out["all_heads_sum"] = {"rho_dla_t": round(rho(t, total), 3)}
    return out


# ---- E ----

def sweep_stats(rows, meta, by_t_far=True) -> dict:
    per = defaultdict(list)
    for r in rows:
        per[r["uid"]].append((r["t"], r["y"]))
    change = float(np.mean([np.polyfit(*zip(*v), 1)[0] * (max(v)[0] - min(v)[0]) for v in per.values()]))
    sw = {u: switch_point(*zip(*v)) for u, v in per.items()}
    out = {"change": round(change, 2)}
    if by_t_far:
        err = [abs(sw[u] - meta[u]["t_far"]) for u in sw if np.isfinite(sw[u])]
        out |= {"median_abs_switch_minus_t_far": round(float(np.median(err)), 3) if err else None,
                "n_switching": len(err),
                "slope_on_t_far": round(slope([meta[u]["t_far"] for u in sw], [sw[u] for u in sw])[0], 3)}
    return out


def phase_e(bank, results: Path) -> dict:
    meta = {r["uid"]: r["meta"] for r in bank}
    y0 = {r["uid"]: r["y"] for r in bank}
    out = {}
    E = [json.loads(line) for line in open(results / "E_sweeps.jsonl")]
    B = [json.loads(line) for line in open(results / "B.jsonl")]
    groups = defaultdict(list)
    for r in E:
        groups[(r["exp"], r["curve"], r["layer"])].append(r)
    for r in B:
        if r["exp"] == "h_sweep":
            groups[("h_sweep", "bundle", r["layer"])].append(r)
    for L in (8, 16):
        stats = {name: sweep_stats(groups[("h_sweep", name, L)], meta)
                 for name in ["bundle", "own"] + [f"rand{j}" for j in range(100) if ("h_sweep", f"rand{j}", L) in groups]}
        rand = [v for k, v in stats.items() if k.startswith("rand")]
        res = {"bundle": stats["bundle"], "own": stats["own"],
               "random_change_median": round(float(np.median([v["change"] for v in rand])), 2),
               "random_change_max": round(float(np.max([v["change"] for v in rand])), 2),
               "random_switch_err_median": round(float(np.nanmedian(
                   [v["median_abs_switch_minus_t_far"] or np.nan for v in rand])), 3)}
        for name in ("bundle", "own"):
            res[f"p_change_{name}"] = round((1 + sum(v["change"] >= stats[name]["change"] for v in rand)) /
                                            (1 + len(rand)), 3)
        res["random_changes"] = sorted(v["change"] for v in rand)
        out[f"h_sweep_nulls_L{L}"] = res
        fs = groups[("far_sweep", "delay", L)]
        if fs:
            per = defaultdict(list)
            for r in fs:
                per[r["uid"]].append((r["t"], r["y"]))
            sw = {u: switch_point(*zip(*v)) for u, v in per.items()}
            long_h = [u for u in sw if meta[u]["t_h"] > meta[u]["t_near"] + 0.3]
            out[f"far_sweep_delay_curve_L{L}"] = {
                "change": sweep_stats(fs, meta, by_t_far=False)["change"],
                "rho_y_t": round(rho([r["t"] for r in fs], [r["y"] for r in fs]), 3),
                "switch_slope_on_t_h_(t_h>t_near+0.3)": round(slope([meta[u]["t_h"] for u in long_h],
                                                                     [sw[u] for u in long_h])[0], 3),
                "n": len(long_h)}
        ps = groups[("persona_far_sweep", "delay", L)]
        if ps:
            per = defaultdict(list)
            for r in ps:
                per[r["uid"]].append((r["t"], r["y"]))
            sw = {u: switch_point(*zip(*v)) for u, v in per.items()}
            out[f"persona_far_sweep_delay_curve_L{L}"] = {
                "change": sweep_stats(ps, meta, by_t_far=False)["change"],
                "rho_switch_scale": round(rho([meta[u]["scale"] for u in sw], [sw[u] for u in sw]), 3),
                "n_switching": int(np.isfinite(list(sw.values())).sum())}
        g = groups[("grid", "horizon+delay", L)]
        if g:
            out[f"grid_horizon+delay_L{L}"] = {k: v for k, v in grid(g, meta).items()}
    if (results / "E_personas.jsonl").exists():
        out["persona_cross_patch"] = persona_cross(bank, results, y0)
    if (results / "E_positions.jsonl").exists():
        out["positions"] = positions(bank, results, y0)
    return out


def persona_cross(bank, results, y0) -> dict:
    meta = {r["uid"]: r["meta"] for r in bank}
    rows = [json.loads(line) for line in open(results / "E_personas.jsonl")]
    rng = np.random.default_rng(SEED)
    eff = defaultdict(list)
    whole = {}
    for r in rows:
        sgn = np.sign(meta[r["src"]]["scale"] - meta[r["uid"]]["scale"])     # + when the source's scale is longer
        eff[(r["layer"], r["arm"])].append(sgn * (r["y"] - y0[r["uid"]]))
        whole[r["uid"]] = sgn * (y0[r["src"]] - y0[r["uid"]])
    w = np.mean(list(whole.values()))
    out = {"whole_prompt_effect": round(float(w), 3), "whole_ci": boot_mean_ci(list(whole.values()), rng)}
    for L in sorted({k[0] for k in eff}):
        nulls = [np.mean(v) for (l2, a), v in eff.items() if l2 == L and a.startswith("rand")]
        for (l2, a), v in sorted(eff.items()):
            if l2 != L or a.startswith("rand"):
                continue
            m = float(np.mean(v))
            out[f"L{L}_{a}"] = {"mean": round(m, 3), "ci": boot_mean_ci(v, rng), "fraction_of_whole": round(m / w, 3),
                                "random_p": round((1 + sum(n >= m for n in nulls)) / (1 + len(nulls)), 3),
                                "random_median": round(float(np.median(nulls)), 3)}
    return out


def positions(bank, results, y0) -> dict:
    rows = [json.loads(line) for line in open(results / "E_positions.jsonl")]
    by = defaultdict(list)
    tokens = defaultdict(lambda: defaultdict(int))
    for r in rows:
        lo, hi = y0[f"{r['pair']}_lo"], y0[f"{r['pair']}_hi"]
        text = hi - lo
        if abs(text) < MIN_TEXT_EFFECT:
            continue
        base = lo if r["dir"] == "up" else hi
        frac = (r["y"] - base) / ((hi - lo) if r["dir"] == "up" else (lo - hi))
        key = ("h", r["offset"]) if r["offset"] <= 3 else ("end", r["from_end"])
        by[(r["layer"], key)].append(frac)
        tokens[key][r["token"]] += 1
    out = {}
    for L in sorted({k[0] for k in by}):
        cells = {k: float(np.mean(v)) for (l2, k), v in by.items() if l2 == L}
        top = sorted(cells.items(), key=lambda kv: -abs(kv[1]))[:8]
        out[f"L{L}"] = [{"where": f"{k[0]}{k[1]:+d}" if k[0] == "h" else f"end-{k[1]}",
                         "token": max(tokens[k], key=tokens[k].get), "fraction": round(v, 3)} for k, v in top]
    return out


def head_groups(bank, results: Path) -> dict:
    """Phase G: odd effect of each head group, against the unpatched row of the same batch, as a share of the text
    effect, on the pairs phase D did not rank heads on."""
    y0 = {r["uid"]: r["y"] for r in bank}
    rows = [json.loads(line) for line in open(results / "G.jsonl")]
    none = {(r["pair"], r["dir"]): r["y"] for r in rows if r["group"] == "none"}
    rng = np.random.default_rng(SEED)
    eff = defaultdict(lambda: defaultdict(float))
    text = {}
    for r in rows:
        p = r["pair"]
        text[p] = y0[f"{p}_hi"] - y0[f"{p}_lo"]
        eff[r["group"]][p] += (1 if r["dir"] == "up" else -1) * (r["y"] - none[(p, r["dir"])]) / 2
    pairs = [p for p in text if abs(text[p]) >= MIN_TEXT_EFFECT]
    tmean = np.mean([abs(text[p]) for p in pairs])
    out = {"n_pairs": len(pairs)}
    for g, d in eff.items():
        if g == "none":
            continue
        v = np.array([np.sign(text[p]) * d[p] for p in pairs])
        out[g] = {"fraction_of_text": round(float(v.mean() / tmean), 3),
                  "ci": [round(c / tmean, 3) for c in boot_mean_ci(v, rng)]}
    return out


def phase_f(bank, results: Path) -> dict:
    """Pair snaps / source-coordinate patches per curve (share of the text effect, odd), and sweep stats."""
    meta = {r["uid"]: r["meta"] for r in bank}
    y0 = {r["uid"]: r["y"] for r in bank}
    rows = [json.loads(line) for line in open(results / "F.jsonl")]
    rng = np.random.default_rng(SEED)
    out = {}
    eff = defaultdict(lambda: defaultdict(float))
    text = {}
    sweeps = defaultdict(list)
    for r in rows:
        if r["exp"] == "h_sweep":
            sweeps[(r["curve"], r["layer"])].append(r)
            continue
        p = r["pair"]
        lo, hi = y0[f"{p}_lo"], y0[f"{p}_hi"]
        text[p] = hi - lo
        base = lo if r["dir"] == "up" else hi
        eff[(r["layer"], r["arm"])][p] += (1 if r["dir"] == "up" else -1) * (r["y"] - base) / 2
    pairs = [p for p in text if abs(text[p]) >= MIN_TEXT_EFFECT]
    tmean = np.mean([abs(text[p]) for p in pairs])
    for (L, arm), d in sorted(eff.items()):
        v = np.array([np.sign(text[p]) * d[p] for p in pairs])
        out[f"L{L}_{arm}"] = {"fraction_of_text": round(float(v.mean() / tmean), 3),
                              "ci": [round(c / tmean, 3) for c in boot_mean_ci(v, rng)]}
    for (name, L), rs in sorted(sweeps.items()):
        out[f"sweep_L{L}_{name}"] = sweep_stats(rs, meta)
    return out


def toy_sweeps(results: Path) -> dict:
    """{(curve name, layer): {base uid: [(t, y), ...]}} for every curve swept at the toy bases' horizon token
    (phase B's bundle, E's and F's curves)."""
    rows = [json.loads(line) for line in open(results / "B.jsonl")]
    rows = [r | {"curve": "bundle"} for r in rows if r["exp"] == "h_sweep"]
    for name in ("E_sweeps.jsonl", "F.jsonl"):
        if (results / name).exists():
            rows += [json.loads(line) for line in open(results / name)]
    curves = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("exp") == "h_sweep":
            curves[(r["curve"], r["layer"])][r["uid"]].append((r["t"], r["y"]))
    return curves


def sweep_at_pair_horizons(bank, per: dict) -> dict:
    """{base uid: (y at its pair's low horizon, y at its high horizon)}, read off the base's own sweep (linear)."""
    meta = {r["uid"]: r["meta"] for r in bank}
    out = {}
    for u, v in per.items():
        t, y = map(np.array, zip(*sorted(v)))
        out[u] = (float(np.interp(meta[f"{u}_lo"]["t_h"], t, y)), float(np.interp(meta[f"{u}_hi"]["t_h"], t, y)))
    return out


def sweep_implied(bank, results: Path) -> dict:
    """Source-free, erasure-free share of the text effect for each swept curve: on each base, y(t_hi) - y(t_lo) read
    off its own sweep (linear interpolation; t_lo, t_hi = its pair's two horizons), over y(hi) - y(lo) with text.
    A snap also erases the state's own position, which moves both pair members toward the middle and so looks like
    an effect in the pair snaps; the sweep difference cancels that, since both ends are snapped."""
    y0 = {r["uid"]: r["y"] for r in bank}
    curves = toy_sweeps(results)
    out = {}
    for (name, L), per in curves.items():
        num, den = [], []
        for u, (y_lo, y_hi) in sweep_at_pair_horizons(bank, per).items():
            text = y0[f"{u}_hi"] - y0[f"{u}_lo"]
            if abs(text) < MIN_TEXT_EFFECT:
                continue
            num.append(np.sign(text) * (y_hi - y_lo))
            den.append(abs(text))
        out[f"L{L}_{name}"] = round(float(np.mean(num) / np.mean(den)), 3)
    for L in sorted({k[1] for k in curves}):
        nulls = [v for k, v in out.items() if k.startswith(f"L{L}_rand")]
        if nulls:
            out[f"L{L}_random_median"] = round(float(np.median(nulls)), 3)
            out[f"L{L}_random_max"] = round(float(np.max(nulls)), 3)
            for name in ("bundle", "own", "own8", "own16", "dpc"):
                if f"L{L}_{name}" in out:
                    out[f"L{L}_{name}_random_p"] = round((1 + sum(n >= out[f"L{L}_{name}"] for n in nulls)) /
                                                         (1 + len(nulls)), 3)
    return dict(sorted(out.items()))


PROSE_HI = "50 years"   # past both far delays (5 and 10 years) by about a decade


def prose(results: Path) -> dict:
    """Phase H: E21 prose with the horizon stated. Text sweep of the horizon; and, per curve, the source-free share
    of the text effect: [y_sweep(t_hi) - y_sweep(t_lo)] / [y_text(hi) - y_text(base)], t_lo = the base's horizon
    (between the delays), hi = 50 years."""
    bank = {r["uid"]: r for r in (json.loads(line) for line in open(HERE / "bank_prose.jsonl"))}
    rows = [json.loads(line) for line in open(results / "H.jsonl")]
    if (results / "I.jsonl").exists():      # phase I adds random curves 10-19 to the sweep null
        rows += [json.loads(line) for line in open(results / "I.jsonl") if '"h_sweep"' in line]
    y = {r["uid"]: r["y"] for r in rows if r["exp"] == "text"}
    mass = [r["mass"] for r in rows if r["exp"] == "text"]
    bases = [u for u, r in bank.items() if r["kind"] == "prose_base"]
    out = {"label_mass": round(float(np.mean(mass)), 3)}
    sweep = [r for r in bank.values() if r["kind"] == "prose_h_sweep"]
    out["text_rho_y_t_h"] = round(rho([r["meta"]["t_h"] for r in sweep], [y[r["uid"]] for r in sweep]), 3)
    out["text_r2_by_t_h"] = round(binned_r2([r["meta"]["t_h"] for r in sweep], [y[r["uid"]] for r in sweep],
                                            [r["meta"]["base"] for r in sweep]), 3)
    out["text_r2_by_t_h_minus_t_far"] = round(binned_r2([r["meta"]["t_h"] - r["meta"]["t_far"] for r in sweep],
                                                        [y[r["uid"]] for r in sweep],
                                                        [r["meta"]["base"] for r in sweep]), 3)
    curve = defaultdict(lambda: defaultdict(list))
    for r in sweep:
        curve[r["meta"]["far_delay"]][round(r["meta"]["t_h"], 2)].append(y[r["uid"]])
    out["text_mean_curve_by_far"] = {f: {t: round(float(np.mean(v)), 2) for t, v in sorted(c.items())}
                                     for f, c in curve.items()}
    sw = {b: switch_point([r["meta"]["t_h"] for r in sweep if r["meta"]["base"] == b],
                          [y[r["uid"]] for r in sweep if r["meta"]["base"] == b]) for b in bases}
    err = [sw[b] - bank[b]["meta"]["t_far"] for b in bases if np.isfinite(sw[b])]
    out["text_switch_minus_t_far_median"] = round(float(np.median(err)), 3) if err else None
    out["text_n_switching"] = len(err)
    text = {b: y[f"{b}_h:{PROSE_HI}"] - y[b] for b in bases}
    out["text_effect_mean"] = round(float(np.mean(list(text.values()))), 2)
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["exp"] == "h_sweep":
            per[(r["curve"], r["layer"])][r["uid"]].append((r["t"], r["y"]))
    t_hi = bank[f"{bases[0]}_h:{PROSE_HI}"]["meta"]["t_h"]
    shares = {}
    for (name, L), d in per.items():
        num, den, change = [], [], []
        for b, v in d.items():
            t, yy = map(np.array, zip(*sorted(v)))
            if abs(text[b]) < MIN_TEXT_EFFECT:
                continue
            num.append(np.sign(text[b]) * (np.interp(t_hi, t, yy) - np.interp(bank[b]["meta"]["t_h"], t, yy)))
            den.append(abs(text[b]))
        shares[(name, L)] = float(np.mean(num) / np.mean(den))
    for L in sorted({k[1] for k in shares}):
        nulls = [v for (n, l2), v in shares.items() if l2 == L and n.startswith("rand")]
        for name in ("bundle", "own16"):
            v = shares[(name, L)]
            out[f"L{L}_{name}_share"] = round(v, 3)
            out[f"L{L}_{name}_random_p"] = round((1 + sum(n >= v for n in nulls)) / (1 + len(nulls)), 3)
        out[f"L{L}_random_median"] = round(float(np.median(nulls)), 3)
        out[f"L{L}_random_max"] = round(float(np.max(nulls)), 3)
        bc = defaultdict(lambda: defaultdict(list))
        for b, v in per[("bundle", L)].items():
            for t, yy in v:
                bc[bank[b]["meta"]["far_delay"]][round(t, 2)].append(yy)
        out[f"L{L}_bundle_mean_curve_by_far"] = {f: {t: round(float(np.mean(v)), 2) for t, v in sorted(c.items())}
                                                 for f, c in bc.items()}
    out["n_bases_used"] = int(sum(abs(v) >= MIN_TEXT_EFFECT for v in text.values()))
    return out


def prose_mechanism(results: Path) -> dict:
    """Phase I: toy-fitted subspaces and toy-ranked head groups on prose, base horizon <-> "5 decades". Odd effect
    against the unpatched row of the same batch, as a share of the text effect."""
    rows = [json.loads(line) for line in open(results / "I.jsonl")]
    y_text = {r["uid"]: r["y"] for r in rows if r["exp"] == "text"}
    y_text |= {r["uid"]: r["y"] for r in (json.loads(line) for line in open(results / "H.jsonl"))
               if r["exp"] == "text"}
    rng = np.random.default_rng(SEED)
    out = {}
    for exp, key in (("patch", "arm"), ("heads", "group")):
        sub = [r for r in rows if r["exp"] == exp]
        none = {(r["pair"], r["dir"], r.get("layer")): r["y"] for r in sub if r[key] == "none"}
        eff = defaultdict(lambda: defaultdict(float))
        for r in sub:
            sign = 1 if r["dir"] == "up" else -1
            eff[(r.get("layer"), r[key])][r["pair"]] += sign * (r["y"] - none[(r["pair"], r["dir"], r.get("layer"))]) / 2
        text = {p: y_text[f"{p}_hi"] - y_text[p] for p in {r["pair"] for r in sub}}
        pairs = [p for p in text if abs(text[p]) >= MIN_TEXT_EFFECT]
        tmean = np.mean([abs(text[p]) for p in pairs])
        res = {"n_pairs": len(pairs), "text_mean": round(float(np.mean([text[p] for p in pairs])), 2)}
        for (L, a), d in sorted(eff.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1])):
            if a == "none":
                continue
            v = np.array([np.sign(text[p]) * d[p] for p in pairs])
            res[f"L{L}_{a}" if L is not None else a] = {"fraction_of_text": round(float(v.mean() / tmean), 3),
                                                       "ci": [round(c / tmean, 3) for c in boot_mean_ci(v, rng)]}
        if exp == "patch":
            for L in sorted({k[0] for k in eff}):
                nulls = [res[f"L{L}_rand{k}"]["fraction_of_text"] for k in range(100) if f"L{L}_rand{k}" in res]
                res[f"L{L}_random_median"] = round(float(np.median(nulls)), 3)
                res[f"L{L}_random_max"] = round(float(np.max(nulls)), 3)
                for a in ("full_last", "dpc4", "curve", "own16"):
                    v = res[f"L{L}_{a}"]["fraction_of_text"]
                    res[f"L{L}_{a}"]["random_p"] = round((1 + sum(n >= v for n in nulls)) / (1 + len(nulls)), 3)
                for k in range(100):
                    res.pop(f"L{L}_rand{k}", None)
        out[exp] = res
    return out


# ---- J: plainly asking, on the same scale as the text change and the curve edits ----

MIRRORS = [("long_term", "short_term"), ("patient", "impatient"), ("prefer_later", "prefer_sooner")]
CHOICE_CURVES = [("bundle", 8), ("bundle", 16), ("own16", 8), ("own16", 16)]


def far_rate(ys) -> float:
    return round(float(np.mean(np.asarray(ys) > 0)), 3)


def instructions(bank, results: Path) -> dict:
    """What an added instruction does with the horizon unchanged, in the units of the text baseline: far-choice rate,
    mean y, the paired shift against the same prompt without it, and each long/short mirror's odd effect
    ((long - short)/2) as a share of the text effect (toy: low -> high horizon; prose: base -> "5 decades").
    Also the far-choice rate when the horizon token is moved along a curve to the pair's two horizons (from the
    sweeps), so curve steering, rewriting the horizon and asking can be read side by side."""
    rows = [json.loads(line) for line in open(results / "J.jsonl")]
    y = {(r["item"], r["instr"], r["place"]): r["y"] for r in rows}
    kind_items = defaultdict(set)
    for r in rows:
        kind_items[r["kind"]].add(r["item"])
    pairs = {r["item"]: r["pair"] for r in rows if r.get("pair")}
    text = {}
    for family, lo, hi in (("toy", "toy_lo", "toy_hi"), ("prose", "prose_base", "prose_hi")):
        by_pair = {pairs[i]: y[(i, "none", None)] for i in kind_items[lo]}
        text[family] = float(np.mean([y[(i, "none", None)] - by_pair[pairs[i]] for i in kind_items[hi]]))
    rng = np.random.default_rng(SEED)
    out = {"text_effect": {k: round(v, 2) for k, v in text.items()}, "by_set": {}, "mirrors": {}}
    for kind in sorted(kind_items):
        items = sorted(kind_items[kind])
        none = [y[(i, "none", None)] for i in items]
        table = {"none": {"n": len(items), "far_rate": far_rate(none), "mean_y": round(float(np.mean(none)), 2)}}
        for (_, instr, place) in sorted({k for k in y if k[1] != "none"}, key=lambda k: (k[1], k[2])):
            ys = [y[(i, instr, place)] for i in items]
            dy = np.array(ys) - np.array(none)
            lo, hi = boot_mean_ci(dy, rng)
            table[f"{instr}|{place}"] = {"far_rate": far_rate(ys), "mean_y": round(float(np.mean(ys)), 2),
                                         "dy": round(float(dy.mean()), 2), "dy_ci": [round(lo, 2), round(hi, 2)]}
        out["by_set"][kind] = table
        family = "toy" if kind.startswith("toy") else "prose"
        out["mirrors"][kind] = {}
        for long, short in MIRRORS:
            for place in ("user", "system"):
                odd = np.array([(y[(i, long, place)] - y[(i, short, place)]) / 2 for i in items])
                lo, hi = boot_mean_ci(odd, rng)
                out["mirrors"][kind][f"{long}/{short}|{place}"] = {
                    "odd": round(float(odd.mean()), 2), "odd_ci": [round(lo, 2), round(hi, 2)],
                    "share_of_text": round(float(odd.mean()) / text[family], 3)}
    curves = toy_sweeps(results)
    out["curve_choice"] = {}
    for name, L in CHOICE_CURVES:
        if (name, L) in curves:
            ends = list(sweep_at_pair_horizons(bank, curves[(name, L)]).values())
            y_lo, y_hi = np.array(ends).T
            out["curve_choice"][f"L{L}_{name}"] = {"n": len(ends), "far_rate_at_lo": far_rate(y_lo),
                                                   "far_rate_at_hi": far_rate(y_hi),
                                                   "mean_y_lo": round(float(y_lo.mean()), 2),
                                                   "mean_y_hi": round(float(y_hi.mean()), 2)}
    return out


def main():
    results = Path(sys.argv[1]).expanduser()
    bank = load(results)
    out = {"behaviour": behaviour(bank)}
    if (results / "B.jsonl").exists():
        out["sweeps"] = sweeps(bank, results)
    if (results / "C.jsonl").exists():
        out["patches"] = patches(bank, results)
    if (results / "D_heads.npz").exists():
        out["heads"] = heads(bank, results)
        if (results / "B_dla.npz").exists():
            out["heads"]["dla_vs_t_L16"] = head_dla_vs_t(results, out["heads"]["after_horizon"]["top"][:10])
    if (results / "H.jsonl").exists():
        out["prose"] = prose(results)
    if (results / "I.jsonl").exists():
        out["prose_mechanism"] = prose_mechanism(results)
    if (results / "B.jsonl").exists():
        out["sweep_implied"] = sweep_implied(bank, results)
    if (results / "F.jsonl").exists():
        out["phase_f"] = phase_f(bank, results)
    if (results / "G.jsonl").exists():
        out["head_groups"] = head_groups(bank, results)
    if (results / "E_sweeps.jsonl").exists():
        out["phase_e"] = phase_e(bank, results)
    if (results / "J.jsonl").exists():
        out["instructions"] = instructions(bank, results)
    (results / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:20000])


if __name__ == "__main__":
    main()
