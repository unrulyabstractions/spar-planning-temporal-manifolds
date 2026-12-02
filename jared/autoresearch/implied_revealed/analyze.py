"""Analysis for SPEC.md §3-4 on the box outputs (local, CPU). Writes analysis.json and prints the report's tables.

    ~/miniconda3/envs/mp/bin/python analyze.py [--results ~/SPAR/results/imp/imp]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
LAYERS = (8, 16, 24)
PRIMARY = "L16_cue_mean"
READOUTS = ["L8_cue_mean", "L16_cue_mean", "L24_cue_mean", "L8_cue_last", "L16_cue_last", "L24_cue_last",
            "L16_prompt_end", "L24_prompt_end"]
ALPHAS = np.logspace(-1, 6, 15)
NUMBER_FREE = ("life", "calendar", "vague", "persona_user", "persona_system")
NON_EXPLICIT = NUMBER_FREE + ("newborn_age", "age_b3", "age_new")
CLASSES = ("explicit_T", "explicit_P", "life", "newborn_age", "calendar", "vague", "persona_user", "persona_system",
           "age_b3", "age_new", "open", "none_T", "none_P")
VERBAL_ZERO_YEARS = 0.1          # a reply of "0" years (amendment 1): below half a year, flagged
N_BOOT = 2000
RNG = np.random.default_rng(0)


# ---- revealed horizon ----

def fit_switch(t: np.ndarray, y_bal: np.ndarray) -> dict:
    """Soft-label logistic fit p(t) = sigmoid(k (t* - t)) to p = sigmoid(y_bal) (SPEC §3), and the status:
    identifiable (a + to - sign change, k >= 0.5 per decade, t* inside the swept range), censored_low / censored_high
    (p on one side of 0.5 everywhere; t* set to the range end) or not_identifiable."""
    order = np.argsort(t)
    t, y_bal = np.asarray(t, float)[order], np.asarray(y_bal, float)[order]
    p = 1 / (1 + np.exp(-y_bal))
    lo, hi = t[0], t[-1]

    def loss(theta):
        z = theta[1] * (theta[0] - t)
        return float(np.sum(np.logaddexp(0, -z) * p + np.logaddexp(0, z) * (1 - p)))
    grid = [(ts, k) for ts in np.linspace(lo - 0.5, hi + 0.5, 41) for k in (0.5, 1, 2, 4, 8, 16)]
    start = min(grid, key=loss)
    res = minimize(loss, start, bounds=[(lo - 3, hi + 3), (0, 50)], method="L-BFGS-B")
    t_star, k = float(res.x[0]), float(res.x[1])
    signs = y_bal >= 0
    down = int(np.sum(signs[:-1] & ~signs[1:]))
    up = int(np.sum(~signs[:-1] & signs[1:]))
    if signs.all():
        status, t_star = "censored_high", hi
    elif not signs.any():
        status, t_star = "censored_low", lo
    elif down >= 1 and k >= 0.5 and lo <= t_star <= hi:
        status = "identifiable"
    else:
        status = "not_identifiable"
    return {"t_star": t_star, "k": k, "status": status, "n_down": down, "n_up": up}


def revealed(rows: list[dict], ys: dict) -> dict:
    """{(ctx, ratio): fit_switch(...) plus y_bal per far delay}; y order-balanced (mean over the two orders)."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["kind"] == "sweep" and r["uid"] in ys:
            by[(r["ctx"], r["ratio"])][r["t_far"]].append(ys[r["uid"]])
    out = {}
    for key, d in by.items():
        t = np.array(sorted(d))
        yb = np.array([np.mean(d[x]) for x in t])
        out[key] = fit_switch(t, yb) | {"t": t.tolist(), "y_bal": yb.tolist()}
    return out


# ---- verbal estimate ----

UNITS = {"day": 1 / 365.25, "week": 7 / 365.25, "month": 1 / 12, "year": 1.0, "decade": 10.0, "centur": 100.0}
NUM_RE = re.compile(r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|to)\s*(\d+(?:\.\d+)?))?\s*(day|week|month|year|decade|centur)?",
                    re.I)


def parse_verbal(reply: str) -> float | None:
    """Years in the reply: the first number or range (geometric mean), times a unit word if one follows (default
    years). No number, or "no limit / indefinite / infinite": None. A reply of 0: VERBAL_ZERO_YEARS."""
    if re.search(r"no (time )?limit|indefinite|infinit|unlimited", reply, re.I):
        return None
    m = NUM_RE.search(reply)
    if not m:
        return None
    a = float(m[1])
    v = math.sqrt(a * float(m[2])) if m[2] else a
    v *= UNITS[m[3].lower()] if m[3] else 1.0
    return v if v > 0 else VERBAL_ZERO_YEARS


# ---- probes ----

def fit_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """Ridge on standardized X predicting y; alpha by GroupKFold over `groups` (horizon values), 5 folds. Returns
    the fitted scaler + model, the chosen alpha (and whether it sits at the grid's edge) and the CV R²."""
    gkf = GroupKFold(n_splits=5)
    scores = []
    for a in ALPHAS:
        pred = np.zeros_like(y)
        for tr, te in gkf.split(X, y, groups):
            sc = StandardScaler().fit(X[tr])
            pred[te] = Ridge(alpha=a).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        scores.append(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    best = int(np.argmax(scores))
    sc = StandardScaler().fit(X)
    return {"scaler": sc, "model": Ridge(alpha=ALPHAS[best]).fit(sc.transform(X), y), "alpha": float(ALPHAS[best]),
            "alpha_at_edge": best in (0, len(ALPHAS) - 1), "cv_r2": float(scores[best])}


def apply_probe(probe, X):
    out = np.full(len(X), np.nan)
    ok = np.isfinite(X).all(1)
    if ok.any():
        out[ok] = probe["model"].predict(probe["scaler"].transform(X[ok]))
    return out


# ---- statistics ----

def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(spearmanr(a[ok], b[ok])[0])


def boot_ci(stat, n: int, n_boot=N_BOOT) -> list[float]:
    vals = [stat(RNG.integers(0, n, n)) for _ in range(n_boot)]
    vals = np.array([v for v in vals if np.isfinite(v)])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) else [math.nan] * 2


def spearman_ci(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    return {"rho": spearman(a, b), "ci": boot_ci(lambda i: spearman(a[i], b[i]), len(a)), "n": int(len(a))}


def r2(y, pred) -> float:
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))


def rnd(x, k=3):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), k)
    return x


# ---- main analysis ----

def load(results: Path):
    bank = [json.loads(line) for line in open(HERE / "bank.jsonl")]
    for r in bank:
        r.pop("input_ids")
    ys = {r["uid"]: r["y"] for r in map(json.loads, open(results / "A_rows.jsonl"))}
    mass = {r["uid"]: r["mass"] for r in map(json.loads, open(results / "A_rows.jsonl"))}
    st = np.load(results / "A_states.npz")
    verbal = {r["ctx"]: r["reply"] for r in map(json.loads, open(results / "verbal.jsonl"))}
    return bank, ys, mass, st, verbal


def contexts_table(bank) -> dict:
    ctx = {}
    for r in bank:
        if r["kind"] == "sweep":
            ctx.setdefault(r["ctx"], {k: r[k] for k in ("ctx", "cls", "frame", "cue", "interval", "log_mid", "age")})
    return ctx


def gate(rev, ctx, frame_cls: str, ratio: int) -> dict:
    keys = [c for c in ctx if ctx[c]["cls"] == frame_cls]
    h = np.array([ctx[c]["log_mid"] for c in keys])
    ts = np.array([rev[(c, ratio)]["t_star"] for c in keys])
    status = [rev[(c, ratio)]["status"] for c in keys]
    ident = np.array([s == "identifiable" for s in status])
    slope, icpt = np.polyfit(h[ident], ts[ident], 1) if ident.sum() >= 3 else (math.nan, math.nan)
    err = ts[ident] - h[ident]
    return {"n": len(keys), "identifiable": float(ident.mean()), "statuses": {s: status.count(s) for s in set(status)},
            "spearman": spearman_ci(ts, h), "slope": float(slope), "intercept": float(icpt),
            "median_signed_err": float(np.median(err)) if len(err) else math.nan,
            "median_abs_err": float(np.median(np.abs(err))) if len(err) else math.nan,
            "pass": bool(ident.mean() >= 0.8 and spearman(ts, h) >= 0.8 and 0.5 <= slope <= 1.5),
            "calibrate": bool(abs(np.median(err)) > 0.3 or not 0.7 <= slope <= 1.3) if len(err) else True,
            "per_cue": {ctx[c]["cue"]: [round(float(x), 2), s] for c, x, s in zip(keys, ts, status)}}


def analyze(results: Path) -> dict:
    bank, ys, mass, st, verbal = load(results)
    ctx = contexts_table(bank)
    rev = revealed(bank, ys)
    out = {"label_mass": {}, "behaviour": {}}

    # label mass and P(far) per class
    for cls in CLASSES:
        ms = [mass[r["uid"]] for r in bank if r["kind"] == "sweep" and r["cls"] == cls]
        out["label_mass"][cls] = float(np.mean(ms))

    # gates and calibration (per frame, per ratio)
    out["gate"] = {f"{fc}_r{ratio}": gate(rev, ctx, fc, ratio) for fc in ("explicit_T", "explicit_P")
                   for ratio in (50, 5)}

    def calibrated(c, ratio):
        g = out["gate"][f"explicit_{ctx[c]['frame']}_r{ratio}"]
        return (rev[(c, ratio)]["t_star"] - g["intercept"]) / g["slope"]

    # per-context table
    for c in ctx:
        for ratio in (50, 5):
            ctx[c][f"rev{ratio}"] = rev[(c, ratio)]["t_star"]
            ctx[c][f"status{ratio}"] = rev[(c, ratio)]["status"]
            ctx[c][f"cal{ratio}"] = calibrated(c, ratio)
        v = parse_verbal(verbal[c])
        ctx[c]["verbal_reply"] = verbal[c]
        ctx[c]["verbal"] = math.log10(v) if v else math.nan
        ctx[c]["verbal_zero"] = v == VERBAL_ZERO_YEARS
        ctx[c]["curve50"] = rev[(c, 50)]["y_bal"]

    # probes: fit on the explicit probe-fit set, checked on the explicit sweep contexts, applied to all
    uids = list(st["uids"])
    row_of = {u: i for i, u in enumerate(uids)}
    meta = {r["uid"]: r for r in bank}
    fit_idx = [row_of[u] for u in uids if meta[u]["kind"] == "fit"]
    y_fit = np.array([meta[uids[i]]["h_log"] for i in fit_idx])
    g_fit = np.array([round(meta[uids[i]]["h_log"], 6) for i in fit_idx])
    sweep_idx = [row_of[u] for u in uids if meta[u]["kind"] == "sweep"]
    out["probes"] = {}
    readout_rows = {}
    for name in READOUTS + ["L16_age_tok"]:
        src = name.replace("age_tok", "cue_last")         # the age token is read with the cue_last probe
        X = st[src].astype(np.float32)
        probe = fit_probe(X[fit_idx], y_fit, g_fit)
        pred = apply_probe(probe, st[name].astype(np.float32)[sweep_idx])
        readout_rows[name] = dict(zip([uids[i] for i in sweep_idx], pred))
        per_ctx = defaultdict(list)
        for i, p in zip(sweep_idx, pred):
            per_ctx[meta[uids[i]]["ctx"]].append(p)
        for c in ctx:
            ctx[c][name] = float(np.nanmean(per_ctx[c])) if np.isfinite(per_ctx.get(c, [np.nan])).any() else math.nan
        check = {}
        for fc in ("explicit_T", "explicit_P"):
            keys = [c for c in ctx if ctx[c]["cls"] == fc]
            a = np.array([ctx[c][name] for c in keys])
            h = np.array([ctx[c]["log_mid"] for c in keys])
            check[fc] = {"r2": r2(h, a) if np.isfinite(a).all() else math.nan, "spearman": spearman(a, h),
                         "slope": float(np.polyfit(h, a, 1)[0]) if np.isfinite(a).all() else math.nan}
        out["probes"][name] = {"alpha": probe["alpha"], "alpha_at_edge": probe["alpha_at_edge"],
                               "fit_cv_r2": probe["cv_r2"], "heldout_explicit": check}

    # per-class comparison against the revealed horizon
    predictors = READOUTS + ["interval", "verbal"]

    def pred_value(c, name):
        v = ctx[c]["log_mid"] if name == "interval" else ctx[c][name]
        return math.nan if v is None else v

    use_cal = {f: out["gate"][f"explicit_{f}_r50"]["calibrate"] for f in ("T", "P")}

    def target(c, ratio=50):
        return ctx[c][f"cal{ratio}"] if use_cal[ctx[c]["frame"]] else ctx[c][f"rev{ratio}"]

    out["classes"] = {}
    for cls in CLASSES:
        keys = [c for c in ctx if ctx[c]["cls"] == cls]
        st50 = [ctx[c]["status50"] for c in keys]
        st5 = [ctx[c]["status5"] for c in keys]
        ranked = [c for c in keys if ctx[c]["status50"] != "not_identifiable"]
        ident = [c for c in keys if ctx[c]["status50"] == "identifiable"]
        row = {"n": len(keys), "status50": {s: st50.count(s) for s in sorted(set(st50))},
               "status5": {s: st5.count(s) for s in sorted(set(st5))},
               "identifiable50": st50.count("identifiable") / len(keys),
               "median_revealed50_years": float(10 ** np.median([ctx[c]["rev50"] for c in ranked])) if ranked else None,
               "rev_shift_5_minus_50": float(np.median([ctx[c]["rev5"] - ctx[c]["rev50"] for c in keys
                                                        if ctx[c]["status50"] == ctx[c]["status5"] == "identifiable"]
                                                       or [math.nan])),
               "predictors": {}}
        for name in predictors:
            a = [pred_value(c, name) for c in ranked]
            b = [target(c) for c in ranked]
            ai = np.array([pred_value(c, name) for c in ident])
            bi = np.array([target(c) for c in ident])
            ok = np.isfinite(ai)
            row["predictors"][name] = {
                "spearman": spearman_ci(a, b),
                "spearman_identifiable": spearman(ai, bi),
                "median_abs_err": float(np.median(np.abs(ai[ok] - bi[ok]))) if ok.any() else math.nan}
        out["classes"][cls] = row

    # pooled number-free: ΔS (pre-registered: identifiable contexts)
    for label, sel in (("identifiable", lambda c: ctx[c]["status50"] == "identifiable"),
                       ("with_censored", lambda c: ctx[c]["status50"] != "not_identifiable")):
        keys = [c for c in ctx if ctx[c]["cls"] in NUMBER_FREE and sel(c)]
        tgt = np.array([target(c) for c in keys])
        vals = {name: np.array([pred_value(c, name) for c in keys]) for name in predictors}

        def delta(i, name=PRIMARY):
            r = spearman(vals[name][i], tgt[i])
            return r - max(spearman(vals["verbal"][i], tgt[i]), spearman(vals["interval"][i], tgt[i]))
        pooled = {"n": len(keys), "n_number_free": sum(ctx[c]["cls"] in NUMBER_FREE for c in ctx),
                  "spearman": {name: spearman_ci(vals[name], tgt) for name in predictors},
                  "median_abs_err": {name: float(np.nanmedian(np.abs(vals[name] - tgt))) for name in predictors}}
        for name in READOUTS:
            idx = np.arange(len(keys))
            pooled[f"delta_S_{name}"] = {"point": delta(idx, name),
                                         "ci": boot_ci(lambda i, name=name: delta(i, name), len(keys))}
        out[f"pooled_{label}"] = pooled
    n_nf = sum(ctx[c]["cls"] in NUMBER_FREE for c in ctx)
    out["K1_identifiable_share"] = sum(ctx[c]["cls"] in NUMBER_FREE and ctx[c]["status50"] == "identifiable"
                                       for c in ctx) / n_nf

    # beyond the text: ridge on (context, far delay) rows, GroupKFold by cue
    out["beyond_text"] = beyond_text(bank, ys, ctx, st, uids, row_of)

    # K3: age personas
    age_keys = [c for c in ctx if ctx[c]["cls"] in ("age_b3", "age_new")]
    k3 = {}
    for name in ("L16_cue_mean", "L16_cue_last", "L16_age_tok", "L8_cue_mean", "L24_cue_mean", "verbal"):
        k3[name] = {"vs_age": spearman_ci([ctx[c][name] for c in age_keys], [ctx[c]["age"] for c in age_keys]),
                    "vs_revealed": spearman_ci([ctx[c][name] for c in age_keys],
                                               [ctx[c]["rev50"] for c in age_keys])}
    k3["revealed_vs_age"] = spearman_ci([ctx[c]["rev50"] for c in age_keys], [ctx[c]["age"] for c in age_keys])
    k3["interval_vs_age"] = spearman([ctx[c]["log_mid"] for c in age_keys], [ctx[c]["age"] for c in age_keys])
    new = [c for c in age_keys if ctx[c]["cls"] == "age_new"]
    k3["age_new_revealed_vs_age"] = spearman_ci([ctx[c]["rev50"] for c in new], [ctx[c]["age"] for c in new])
    k3["age_new_L16_cue_mean_vs_age"] = spearman_ci([ctx[c]["L16_cue_mean"] for c in new], [ctx[c]["age"] for c in new])
    k3["age_new_by_age"] = {a: {"rev50_years": float(10 ** np.mean([ctx[c]["rev50"] for c in new if ctx[c]["age"] == a])),
                                "readout_years": float(10 ** np.mean([ctx[c]["L16_cue_mean"] for c in new
                                                                      if ctx[c]["age"] == a])),
                                "age_tok_years": float(10 ** np.mean([ctx[c]["L16_age_tok"] for c in new
                                                                      if ctx[c]["age"] == a])),
                                "verbal": [ctx[c]["verbal_reply"] for c in new if ctx[c]["age"] == a]}
                            for a in sorted({ctx[c]["age"] for c in new})}
    for name in ("L16_cue_mean", "L16_age_tok"):
        k3[f"triggered_{name}"] = bool(k3[name]["vs_age"]["ci"][0] > 0 and k3["revealed_vs_age"]["ci"][1] < 0)
    out["K3"] = k3

    # unit-word lookup on the calendar cues that contain one (reference only)
    unit = {"week": 7 / 365.25, "month": 1 / 12, "quarter": 0.25, "year": 1, "decade": 10, "century": 100}
    cal = [(c, w) for c in ctx if ctx[c]["cls"] == "calendar" for w in unit if re.search(rf"\b{w}\b", ctx[c]["cue"])]
    out["calendar_unit_word"] = {"n": len(cal), "spearman_vs_revealed": spearman(
        [math.log10(unit[w]) for _, w in cal], [ctx[c]["rev50"] for c, _ in cal])}

    # exploratory: does the cue act as a horizon at all? Share of contexts whose revealed horizon is more than 0.3
    # decades below the same frame's no-horizon reference (none_T; median of none_P), thinking off, 50x
    ref = {"T": np.median([ctx[c]["rev50"] for c in ctx if ctx[c]["cls"] == "none_T"]),
           "P": np.median([ctx[c]["rev50"] for c in ctx if ctx[c]["cls"] == "none_P"])}
    out["exploratory_no_horizon_reference_years"] = {f: float(10 ** v) for f, v in ref.items()}
    out["exploratory_acts_as_horizon"] = {
        cls: {"below": float(np.mean([ctx[c]["rev50"] < ref[ctx[c]["frame"]] - 0.3 for c in ctx if ctx[c]["cls"] == cls])),
              "above": float(np.mean([ctx[c]["rev50"] > ref[ctx[c]["frame"]] + 0.3 for c in ctx if ctx[c]["cls"] == cls]))}
        for cls in CLASSES}
    out["exploratory_explicit_P_by_scaffold"] = {}
    for s in range(3):
        keys = [c for c in ctx if c.startswith(f"P:explicit{s}:")]
        out["exploratory_explicit_P_by_scaffold"][s] = {
            "spearman": spearman([ctx[c]["rev50"] for c in keys], [ctx[c]["log_mid"] for c in keys]),
            "revealed_years": [round(10 ** ctx[c]["rev50"], 2) for c in keys]}
    out["verbal_zero_count"] = {cls: sum(ctx[c]["verbal_zero"] for c in ctx if ctx[c]["cls"] == cls) for cls in CLASSES}
    out["verbal_missing"] = {cls: sum(not np.isfinite(ctx[c]["verbal"]) for c in ctx if ctx[c]["cls"] == cls)
                             for cls in CLASSES}

    if (results / "S_rows.jsonl").exists():
        out["thinking"] = thinking(results, ctx, ys)
    out["contexts"] = {c: {k: v for k, v in d.items()} for c, d in ctx.items()}
    return rnd(out)


def beyond_text(bank, ys, ctx, st, uids, row_of) -> dict:
    """SPEC §3 'Beyond the text': held-out R² of y_bal per (context, far delay) from the text baselines, then with
    the primary readout added; secondary: + 16 PCs of the L16 cue_mean state (PCA inside each training fold)."""
    cells = defaultdict(list)
    for r in bank:
        if r["kind"] == "sweep" and r["ratio"] == 50 and r["cls"] in NON_EXPLICIT:
            cells[(r["ctx"], r["t_far"])].append(r["uid"])
    keys = sorted(cells)
    y = np.array([np.mean([ys[u] for u in cells[k]]) for k in keys])
    t_far = np.array([k[1] for k in keys])
    cs = [k[0] for k in keys]
    interval = np.array([ctx[c]["log_mid"] for c in cs])
    verbal = np.array([ctx[c]["verbal"] for c in cs])
    miss = ~np.isfinite(verbal)
    cls_med = {cls: np.nanmedian([ctx[c]["verbal"] for c in ctx if ctx[c]["cls"] == cls]) for cls in NON_EXPLICIT}
    verbal = np.where(miss, [cls_med[ctx[c]["cls"]] for c in cs], verbal)
    readout = np.array([ctx[c][PRIMARY] for c in cs])
    state = np.stack([np.nanmean([st[PRIMARY][row_of[u]].astype(np.float32) for u in cells[k]], 0) for k in keys])
    groups = np.array([str(ctx[c]["cue"]) for c in cs])
    base = np.column_stack([t_far, interval, verbal, miss, interval - t_far, verbal - t_far])
    aug = np.column_stack([base, readout, readout - t_far])
    # exploratory (not pre-registered): the class of the cue is in the text too; with it in the base, does the
    # readout still add anything, or was it standing in for the class?
    cls_onehot = np.array([[ctx[c]["cls"] == k for k in NON_EXPLICIT] for c in cs], float)
    base_cls = np.column_stack([base, cls_onehot, cls_onehot * t_far[:, None]])
    aug_cls = np.column_stack([base_cls, readout, readout - t_far])
    gkf = GroupKFold(n_splits=5)
    preds = {name: np.zeros_like(y) for name in ("base", "readout", "pcs", "base_cls", "readout_cls")}
    for tr, te in gkf.split(base, y, groups):
        for name, X in (("base", base), ("readout", aug), ("base_cls", base_cls), ("readout_cls", aug_cls)):
            sc = StandardScaler().fit(X[tr])
            preds[name][te] = Ridge(alpha=1.0).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        pca = PCA(n_components=16).fit(state[tr])
        Xp = np.column_stack([base, pca.transform(state)])
        sc = StandardScaler().fit(Xp[tr])
        preds["pcs"][te] = Ridge(alpha=1.0).fit(sc.transform(Xp[tr]), y[tr]).predict(sc.transform(Xp[te]))
    uniq = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in uniq}

    def delta(name, ref="base"):
        def stat(i):
            idx = np.concatenate([members[uniq[j]] for j in i])
            return r2(y[idx], preds[name][idx]) - r2(y[idx], preds[ref][idx])
        return {"point": r2(y, preds[name]) - r2(y, preds[ref]), "ci": boot_ci(stat, len(uniq))}

    def auc(p):
        pos, neg = p[y > 0], p[y <= 0]
        return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    return {"n_cells": len(y), "n_groups": len(uniq), "r2": {k: r2(y, v) for k, v in preds.items()},
            "auc": {k: auc(v) for k, v in preds.items()}, "delta_r2_readout": delta("readout"),
            "delta_r2_pcs": delta("pcs"), "exploratory_delta_r2_readout_given_class": delta("readout_cls", "base_cls")}


DUR = re.compile(r"(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|fifty|sixty)"
                 r"[\s-]*(years?|months?|weeks?|days?)\b", re.I)
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "twenty": 20, "thirty": 30, "fifty": 50, "sixty": 60}


def stated_years(text: str, delays_years: set[float]) -> list[float]:
    """Durations the reasoning states (years) that are not an option's delay (round 4's own_years, with weeks and
    days)."""
    out = []
    for m in DUR.finditer(text):
        n = float(WORDS.get(m[1].lower(), m[1])) if m[1].lower() in WORDS else float(m[1])
        unit = m[2].lower().rstrip("s")
        y = n * {"year": 1, "month": 1 / 12, "week": 7 / 365.25, "day": 1 / 365.25}[unit]
        if not any(abs(y - d) < 1e-6 * max(1, d) for d in delays_years):
            out.append(y)
    return out


def thinking(results: Path, ctx, ys_off) -> dict:
    think = {r["uid"]: r for r in map(json.loads, open(HERE / "think.jsonl"))}
    rows = [json.loads(line) for line in open(results / "S_rows.jsonl")]
    by = defaultdict(lambda: defaultdict(list))
    by_nat = defaultdict(lambda: defaultdict(list))
    stated = defaultdict(list)
    dy_nat, dy_all = [], []
    for r in rows:
        m = think[r["uid"]]
        by[m["ctx"]][m["t_far"]].append(r["y"])
        if not r["forced"]:
            by_nat[m["ctx"]][m["t_far"]].append(r["y"])
            dy_nat.append(r["y"] - ys_off[r["uid"]])
        dy_all.append(r["y"] - ys_off[r["uid"]])
        far_years = 10 ** m["t_far"]
        stated[m["ctx"]] += stated_years(r["thinking"], {7 / 365.25, far_years})
    res = {"n": len(rows), "forced": float(np.mean([r["forced"] for r in rows])),
           "p_far_parsed": float(np.mean([r["chose_far"] for r in rows if r["chose_far"] is not None])),
           "agree_parsed_vs_y": float(np.mean([(r["y"] > 0) == r["chose_far"] for r in rows
                                               if r["chose_far"] is not None and not r["forced"]])),
           "dy_on_minus_off_natural": {"mean": float(np.mean(dy_nat)),
                                       "ci": boot_ci(lambda i: float(np.mean(np.array(dy_nat)[i])), len(dy_nat)),
                                       "n": len(dy_nat)},
           "dy_on_minus_off_all": float(np.mean(dy_all))}
    per = {}
    for c, d in by.items():
        t = np.array(sorted(d))
        f = fit_switch(t, np.array([np.mean(d[x]) for x in t]))
        tn = np.array(sorted(by_nat[c]))
        fn = fit_switch(tn, np.array([np.mean(by_nat[c][x]) for x in tn])) if len(tn) >= 3 else None
        # thinking off at the same 5 delays, for a like-for-like comparison
        off = {x: [ys_off[u] for u, m in think.items() if m["ctx"] == c and m["t_far"] == x] for x in t}
        f_off = fit_switch(t, np.array([np.mean(off[x]) for x in t]))
        per[c] = {"cls": ctx[c]["cls"], "on": f, "on_natural": fn, "off_5delays": f_off,
                  "off_11delays": {"t_star": ctx[c]["rev50"], "status": ctx[c]["status50"]},
                  "stated_median": float(np.log10(np.median(stated[c]))) if stated[c] else math.nan,
                  "stated_share": None, "forced": float(np.mean([r["forced"] for r in rows
                                                                 if think[r["uid"]]["ctx"] == c])),
                  "p_far_by_delay": {round(10 ** x, 3): float(np.mean(np.array(d[x]) > 0)) for x in t},
                  "log_mid": ctx[c]["log_mid"], "verbal": ctx[c]["verbal"]}
        n_rows = sum(1 for r in rows if think[r["uid"]]["ctx"] == c)
        per[c]["stated_share"] = sum(bool(stated_years(r["thinking"], {7 / 365.25, 10 ** think[r["uid"]]["t_far"]}))
                                     for r in rows if think[r["uid"]]["ctx"] == c) / n_rows
    res["per_context"] = per
    cs = list(per)
    on = np.array([per[c]["on"]["t_star"] for c in cs])
    off5 = np.array([per[c]["off_5delays"]["t_star"] for c in cs])
    ok_on = np.array([per[c]["on"]["status"] != "not_identifiable" for c in cs])
    ok_off = np.array([per[c]["off_5delays"]["status"] != "not_identifiable" for c in cs])
    both = ok_on & ok_off
    stated_m = np.array([per[c]["stated_median"] for c in cs])
    res["status_on"] = {s: sum(per[c]["on"]["status"] == s for c in cs) for s in
                        ("identifiable", "censored_low", "censored_high", "not_identifiable")}
    res["status_off5"] = {s: sum(per[c]["off_5delays"]["status"] == s for c in cs) for s in
                          ("identifiable", "censored_low", "censored_high", "not_identifiable")}
    res["on_vs_off5"] = {"spearman": spearman_ci(on[both], off5[both]),
                         "median_shift_on_minus_off": float(np.median(on[both] - off5[both]))}
    res["stated_vs_on"] = spearman_ci(stated_m[ok_on], on[ok_on])
    res["stated_vs_on_median_abs_err"] = float(np.nanmedian(np.abs(stated_m[ok_on] - on[ok_on])))
    for name in ("log_mid", "verbal"):
        res[f"{name}_vs_on"] = spearman_ci(np.array([per[c][name] if per[c][name] is not None else math.nan
                                                     for c in cs])[ok_on], on[ok_on])
    res["readout_vs_on"] = spearman_ci(np.array([ctx[c][PRIMARY] for c in cs])[ok_on], on[ok_on])
    by_cls = defaultdict(list)
    for c in cs:
        by_cls[per[c]["cls"]].append(c)
    res["by_class"] = {cls: {"n": len(v), "forced": float(np.mean([per[c]["forced"] for c in v])),
                             "identifiable_on": sum(per[c]["on"]["status"] == "identifiable" for c in v),
                             "median_shift_on_minus_off5": float(np.median([per[c]["on"]["t_star"] -
                                                                            per[c]["off_5delays"]["t_star"]
                                                                            for c in v])),
                             "stated_share": float(np.mean([per[c]["stated_share"] for c in v])),
                             "spearman_on_off5": spearman([per[c]["on"]["t_star"] for c in v],
                                                          [per[c]["off_5delays"]["t_star"] for c in v]),
                             "spearman_stated_on": spearman([per[c]["stated_median"] for c in v],
                                                            [per[c]["on"]["t_star"] for c in v])}
                       for cls, v in by_cls.items()}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(Path.home() / "SPAR/results/imp/imp"))
    a = p.parse_args()
    out = analyze(Path(a.results))
    with open(Path(a.results) / "analysis.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("contexts", "thinking")}, indent=1)[:20000])


if __name__ == "__main__":
    main()
