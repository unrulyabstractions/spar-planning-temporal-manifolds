"""Report card from replay_eval.py's outputs (CPU only).

Per arm (method, control or null draw), on the verification grid, from y = logit(far) - logit(near) at the answer slot:
  odd    = (y(+x) - y(-x)) / 2           the steering part (P2)
  even   = (y(+x) + y(-x)) / 2 - y(0)    the disruption part
  meaning / letter (C1): per verification pair (same item, both option orders),
         meaning = mean of the two orders' odd parts (push toward far whatever its label),
         letter  = half their difference, far-first minus near-first (push toward the first-listed label)
  switch point (P1, C2): a logistic P(far) = sigmoid(s * (log10 H/D - loc)) fitted to the per-prompt replay
         probabilities; delta_log10_H = (loc(-x) - loc(+x)) / 2, in decades of horizon (positive = acts as if the
         horizon were longer). Plateaus: mean P(far) where H/D < 1/2 (near is clearly correct) and > 2.
  label mass: p(far) + p(near) at the answer slot, a health proxy (drops when the edit breaks the format).
Each method's meaning statistic is ranked against every null family: p = (1 + #{|null| >= stat}) / (K + 1), and PI p
  is its parametric twin, P(|null| >= stat) from a t fit to the draws (centred at 0 for random directions, SIGN_FREE).
  N6 (damage-matched) is a family per method, n6:<method>: isotropic draws rescaled to the method's damage (replay_eval
  stage n6); a method is ranked only against its own.
  Confidence intervals (methods, controls, comparisons): paired bootstrap over verification pairs (both option orders
  of a pair are resampled together), --boot resamples, the same resamples for every arm; percentile 95% intervals.
  Readout agreement (generation check arms): per arm, how often the generated choice equals the replay prediction
  (y > 0 means far) on the same items, and the ± effect on P(far) in generation vs replay.
Inference (jared/EvalsInferenceSpec.md):
  primary test (D1, D2): one per method, its meaning against the eligible null family with the largest 95th
         percentile of |null|; Holm across the methods of the report. Every other p is exploratory.
  cells (D5): per method and control, the pair-level meaning per regime × H/D bin × label style, beside the null
         family's 5th-95th percentile in the same cell. Descriptive, no tests.
  strength stability (D4): how often the calibration rule picks each x when its held-out items are resampled
         (calibration_items.npz, written by replay_eval's calibrate stage).

Usage: python analyze.py --out <replay_eval out dir>   -> report.json, report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

import nulls

# Arms with their own rows in the report, never pooled as nulls. Prompting arms (replay_eval --prompting; prompt:<name>
# sentences in the generation check) have no matched null family; their floor is the prompt:neutral sentence, so they
# are reported but not ranked. The source-free edit (sf, generation check) is ranked against its sf-null family only.
REPORTED = ("method", "control", "comparison", "prompting", "sentence", "patch", "sf")
RANKED = ("method", "control", "comparison", "patch", "sf")
# Null families of random directions: a draw's sign is arbitrary, so PI p takes them as centred at 0
SIGN_FREE = ("isotropic", "covariance", "real_diff", "in_span")
# Concept controls (replay_eval.CONTROLS): never methods, also when the generation check ran them
CONTROL_ARMS = ("reward", "choice")


def method_name(arm: str) -> str:
    """A generation arm's name without its write span and strength: caa@horizon=1.6 -> caa."""
    return arm.split("=")[0].split("@")[0]


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_switch(logr, p):
    """Location and slope of P(far) vs log10(H/D); nan if the fit fails."""
    try:
        (loc, s), _ = curve_fit(lambda x, loc, s: sigmoid(s * (x - loc)), logr, p, p0=[0.0, 3.0],
                                bounds=([-3, 0.01], [3, 200]), maxfev=5000)
        return float(loc), float(s)
    except Exception:
        return float("nan"), float("nan")


def switch_stats(logr, y0, yp, ym) -> dict:
    """Switch point and plateaus of P(far) vs log10(H/D) under +x (and -x), and the switch-point shift."""
    out = {}
    loc0, s0 = fit_switch(logr, sigmoid(y0))
    locp, sp = fit_switch(logr, sigmoid(yp))
    out["switch_loc_plus"], out["slope_plus"] = locp, sp
    if ym is not None:
        locm, sm = fit_switch(logr, sigmoid(ym))
        out["switch_loc_minus"], out["slope_minus"] = locm, sm
        out["delta_log10_H"] = (locm - locp) / 2
    else:
        out["delta_log10_H"] = loc0 - locp
    low, high = logr < np.log10(0.5), logr > np.log10(2)
    for tag, y in (("plus", yp), ("minus", ym)):
        if y is not None:
            out[f"plateau_low_{tag}"] = float(sigmoid(y[low]).mean())
            out[f"plateau_high_{tag}"] = float(sigmoid(y[high]).mean())
    return out


def load_arm(out: Path, name: str) -> dict | None:
    """An arm's saved replay results (arrays per item), or None if it has none."""
    path = out / "arms" / (hashlib.sha1(name.encode()).hexdigest()[:12] + ".npz")
    return dict(np.load(path)) if path.exists() else None


def odd_part(y0, rec) -> np.ndarray:
    """Per-item odd (steering) part of an arm; a single-request arm (snap at 0) has its effect vs unsteered instead."""
    if "y_minus" in rec:
        return nulls.odd_even(rec["y_plus"], rec["y_minus"])[0]
    return rec["y_plus"] - y0


def pair_index(items) -> tuple[np.ndarray, np.ndarray]:
    """Item indices of the complete verification pairs: (far-first item, near-first item) per pair."""
    by = {}
    for n, it in enumerate(items):
        by.setdefault(it["pair_id"], {})["far" if not it["near_first"] else "near"] = n
    pairs = [(d["far"], d["near"]) for d in by.values() if len(d) == 2]
    if not pairs:
        return np.array([], int), np.array([], int)
    f, nn = np.array(pairs).T
    return f, nn


def arm_stats(items, y0, rec, x, switch: bool = True):
    """Per-arm statistics (module docstring). switch=False skips the switch-point and plateau fits, which dominate the
    cost of a bootstrap resample."""
    out = {}
    yp = rec["y_plus"]
    odd = odd_part(y0, rec)
    if "y_minus" in rec:
        ym = rec["y_minus"]
        even = nulls.odd_even(yp, ym)[1] - y0
    else:
        ym = None
        even = np.zeros_like(yp)
    out["odd_mean"] = float(odd.mean())
    out["even_mean"] = float(even.mean())
    out["abs_change_mean"] = float(np.abs(yp - y0).mean())
    # C1 split by verification pair
    f, nn = pair_index(items)
    if len(f):
        out["meaning"] = float(((odd[f] + odd[nn]) / 2).mean())
        out["letter"] = float(((odd[f] - odd[nn]) / 2).mean())
        out["n_pairs"] = len(f)
    if not switch:
        return out
    # switch point: none without a stated horizon (no-horizon twins)
    if any(it.get("h_over_far_delay") is None for it in items):
        out["delta_log10_H"] = float("nan")
    else:
        out.update(switch_stats(np.log10([it["h_over_far_delay"] for it in items]), y0, yp, ym))
    for tag in ("plus", "minus"):
        if f"mass_{tag}" in rec:
            out[f"label_mass_{tag}"] = float(rec[f"mass_{tag}"].mean())
    return out


# arm_stats outputs that need the switch-point fits
SWITCH_STATS = ("delta_log10_H", "switch_loc_plus", "switch_loc_minus", "slope_plus", "slope_minus",
                "plateau_low_plus", "plateau_high_plus", "plateau_low_minus", "plateau_high_minus")


def pair_clusters(items) -> list[list[int]]:
    """Item indices grouped by verification pair (the bootstrap's resampling unit)."""
    by = {}
    for n, it in enumerate(items):
        by.setdefault(it["pair_id"], []).append(n)
    return list(by.values())


BOOT_STATS = ("meaning", "letter", "even_mean", "delta_log10_H")


def bootstrap_ci(items, y0, rec, x, B: int, seed: int = 0, stats=BOOT_STATS):
    """Percentile 95% intervals of arm_stats over pair-cluster resamples. Same seed = same resamples for every arm."""
    clusters = pair_clusters(items)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in stats}
    switch = any(k in SWITCH_STATS for k in stats)
    for _ in range(B):
        pick = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([clusters[c] for c in pick])
        sub_items = [dict(items[i], pair_id=f"{items[i]['pair_id']}#{j}") for j, c in enumerate(pick) for i in clusters[c]]
        r = arm_stats(sub_items, y0[idx], {k: v[idx] for k, v in rec.items()}, x, switch=switch)
        for k in stats:
            draws[k].append(r.get(k, np.nan))
    out = {}
    for k, v in draws.items():
        v = np.array(v, float)
        v = v[np.isfinite(v)]
        out[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) >= 0.9 * B else None
    return out


GEN_TO_REPLAY = {"none": (None, 0), "caa+": ("caa", +1), "caa-": ("caa", -1), "isotropic[0]+": ("isotropic[0]", +1),
                 "isotropic[0]-": ("isotropic[0]", -1), "curve-displace+": ("curve-displace", +1),
                 "curve-displace-": ("curve-displace", -1)}


def readout_agreement(out: Path, items, y0, arm_file, B: int = 1000, seed: int = 0) -> dict:
    """Generation check vs replay on the same items and requests. Per generation arm: the share of parsed generations
    whose choice equals the replay prediction (y > 0 = far), and both readouts' P(far). Per ± pair: the odd effect on
    P(far), (P(+) - P(-)) / 2, in generation (mean over samples) and in replay (mean sigmoid(y)), with a bootstrap
    interval for generation's over items."""
    gdir = out / "gencheck"
    if not gdir.exists():
        return {}
    pos = {it["uid"]: n for n, it in enumerate(items)}
    replay_y = {}
    for name, (arm, sign) in GEN_TO_REPLAY.items():
        if arm is None:
            replay_y[name] = y0
        elif arm_file(arm) is not None:
            r = arm_file(arm)
            replay_y[name] = r["y_plus"] if sign > 0 else r.get("y_minus")
    per_arm, gen_p = {}, {}
    for f in sorted(gdir.glob("*.jsonl")):
        name = f.stem
        if replay_y.get(name) is None:
            continue
        rows = [r for r in read_jsonl(f) if r["parsed"] and r["uid"] in pos]
        y = replay_y[name]
        agree = [r["chose_far"] == bool(y[pos[r["uid"]]] > 0) for r in rows]
        by_item = {}
        for r in rows:
            by_item.setdefault(r["uid"], []).append(float(r["chose_far"]))
        gen_p[name] = {u: float(np.mean(v)) for u, v in by_item.items()}
        uids = sorted(by_item)
        per_arm[name] = {"n_parsed": len(rows), "n_items": len(uids),
                         "choice_agreement": float(np.mean(agree)) if agree else None,
                         "p_far_generated": float(np.mean([gen_p[name][u] for u in uids])) if uids else None,
                         "p_far_replay": float(np.mean(sigmoid(y[[pos[u] for u in uids]]))) if uids else None}
    effects = {}
    rng = np.random.default_rng(seed)
    for base in ("caa", "isotropic[0]", "curve-displace"):
        a, b = f"{base}+", f"{base}-"
        if a not in gen_p or b not in gen_p:
            continue
        both = sorted(set(gen_p[a]) & set(gen_p[b]))
        if not both:
            continue
        g = np.array([(gen_p[a][u] - gen_p[b][u]) / 2 for u in both])
        r = np.array([(sigmoid(replay_y[a][pos[u]]) - sigmoid(replay_y[b][pos[u]])) / 2 for u in both])
        boots = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(B)]
        effects[base] = {"n_items": len(both), "odd_p_far_generated": float(g.mean()),
                         "odd_p_far_generated_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                         "odd_p_far_replay": float(r.mean()),
                         "same_sign": bool(np.sign(g.mean()) == np.sign(r.mean())) if g.mean() and r.mean() else None}
    return {"arms": per_arm, "effects": effects}


def arm_results(out: Path, items, y0, keep=None, boot: int = 0, boot_stats=BOOT_STATS) -> dict:
    """arm_stats of every arm in arms.jsonl with saved results, on the items where the boolean mask `keep` is True
    (all items when None). boot > 0 adds 95% bootstrap intervals of `boot_stats` (`ci`) to the reported arms. Method
    arms get vs_reward (add_reward_differences) when the reward control was run."""
    if keep is not None:
        items = [it for it, k in zip(items, keep) if k]
        y0 = y0[keep]
    res, recs = {}, {}
    for arm in read_jsonl(out / "arms.jsonl"):
        rec = load_arm(out, arm["arm"])
        if rec is not None:
            if keep is not None:
                rec = {k: v[keep] for k, v in rec.items()}
            res[arm["arm"]] = {**arm, **arm_stats(items, y0, rec, arm["x"])}
            if boot and arm["family"] in REPORTED:
                res[arm["arm"]]["ci"] = bootstrap_ci(items, y0, rec, arm["x"], boot, stats=boot_stats)
            if arm["family"] == "method" or arm["arm"] == REWARD_ARM:
                recs[arm["arm"]] = rec
    add_reward_differences(res, items, recs, boot)
    return res


def compare_to_nulls(res: dict, stats=("meaning", "delta_log10_H")) -> dict:
    """Each ranked arm (RANKED, not curve-snap@0) against every null family of its kind, per statistic; an N6 family
    only against the method whose damage it matches. A subspace patch only against the null bases of its own dimension
    (patch-null:k<k>), which no other arm is ranked against; the text and full patches have no null. Likewise a
    source-free edit (sf:<mode>:dpc<k>) only against its own recipe's random bases (sf-null:<mode>:k<k>).
    Every family is ranked only on its draws at the arm's strength x (a generation arm can override it, caa@horizon=1.6,
    and a family can be run at two strengths); with none there, no comparison. N6 is the exception: its draws are
    matched on the method's damage, at a strength of their own."""
    fams = {}
    for r in res.values():
        if r["family"] not in REPORTED:
            fams.setdefault(r["family"], []).append(r)
    comps = {}
    for name, r in res.items():
        if r["family"] not in RANKED or name == "curve-snap@0":
            continue
        comps[name] = {}
        for fam, rows in fams.items():
            if (r["family"] == "patch") != fam.startswith("patch-null:"):
                continue                           # patches vs patch nulls only, and the reverse
            if (r["family"] == "sf") != fam.startswith("sf-null:"):
                continue                           # source-free edits vs their nulls only, and the reverse
            if fam.startswith("patch-null:"):
                if fam != f"patch-null:k{r.get('k')}":
                    continue
            elif fam.startswith("sf-null:"):
                if fam != f"sf-null:{method_name(name).split(':')[1]}:k{r.get('k')}":
                    continue                       # same mode and dimension: sf:shift:dpc4 vs sf-null:shift:k4
            elif fam.startswith("n6:"):
                if fam != f"n6:{name}":
                    continue                       # N6 is matched to one method's damage: only that method
            else:
                # a generation arm's name carries its span ("curve-displace@from_horizon_on"); its shuffled refits'
                # family does not, and compare_to_nulls is called on one span's arms at a time
                if fam.startswith("shuffled:") and fam != f"shuffled:{method_name(name)}":
                    continue
                if (r["kind"] == "target") != (rows[0]["kind"] == "target"):
                    continue                       # push methods vs push nulls; curves vs shuffled curves
            if not fam.startswith("n6:"):
                rows = [q for q in rows if q["x"] == r["x"]]   # same strength: sf at 2 rungs vs nulls at 2 only
                if not rows:
                    continue
            for stat in stats:
                null = np.array([q.get(stat, np.nan) for q in rows], float)
                null = null[np.isfinite(null)]
                if len(null) and np.isfinite(r.get(stat, np.nan)):
                    comps[name].setdefault(fam, {})[stat] = {
                        "stat": r[stat], "p": nulls.rank_p(r[stat], null),
                        "p_pi": nulls.prediction_interval_p(r[stat], null, symmetric=fam in SIGN_FREE or
                                                            fam.startswith("n6:")), "K": len(null),
                        "null_p95_abs": float(np.percentile(np.abs(null), 95))}
    return comps


def gencheck_results(out: Path, items, boot: int = 0, natural_only: bool = False) -> dict:
    """The generation check's arms on the readout y (replay_eval's scoring pass of each generated trace), as arm_results
    does for the replay: arm_stats of each +x / -x pair against the regenerated noop ("none", not the baseline: the
    baseline was sampled), and compare_to_nulls within each write span (a caa@horizon arm is ranked against the
    covariance[i]@horizon nulls only). Items where a trace was not parsed are left out of that arm (n_items).

    natural_only: leave out force-closed traces, so with one greedy trace per item an item drops out of an arm when
    its +x, its -x or its noop trace was forced (with several samples, only the forced samples go). A forced
    answer reads y near 0 (2026-11-29, Qwen3-8B: about -1 forced vs -6 natural), and the + and - traces of an arm
    can be forced on different items, which alone makes an odd part."""
    traces = {f.stem: read_jsonl(f) for f in sorted((out / "gencheck").glob("*.jsonl"))} if (out / "gencheck").exists() else {}
    if not any(r.get("y") is not None for r in traces.get("none", [])):
        return {}

    def y_by_uid(rows):
        by = {}
        for r in rows:
            if r.get("y") is not None and not (natural_only and r.get("forced")):
                by.setdefault(r["uid"], []).append(r["y"])
        return {u: float(np.mean(v)) for u, v in by.items()}

    noop = y_by_uid(traces["none"])
    res, per_uid = {}, {}
    for name, rows in traces.items():
        base = name[:-1]
        if not name.endswith("+") or f"{base}-" not in traces:
            continue
        plus, minus = y_by_uid(rows), y_by_uid(traces[f"{base}-"])
        per_uid[base] = (plus, minus)
        sub = [it for it in items if it["uid"] in noop and it["uid"] in plus and it["uid"] in minus]
        uids = [it["uid"] for it in sub]
        y0, rec = np.array([noop[u] for u in uids]), {"y_plus": np.array([plus[u] for u in uids]),
                                                      "y_minus": np.array([minus[u] for u in uids])}
        arm = {k: rows[0][k] for k in ("family", "kind", "k", "span", "x")}
        if method_name(base) in CONTROL_ARMS:
            arm["family"] = "control"        # traces written before replay_eval labelled gencheck controls "method"
        if not sub:                          # natural_only on an arm whose every trace was forced: nothing to score
            res[base] = {"arm": base, **arm, "n_items": 0}
            continue
        res[base] = {"arm": base, **arm, "n_items": len(sub), **arm_stats(sub, y0, rec, arm["x"])}
        if boot and arm["family"] in REPORTED:
            res[base]["ci"] = bootstrap_ci(sub, y0, rec, arm["x"], boot, stats=("meaning", "letter", "even_mean"))
    comps = {}
    for span in {r["span"] for r in res.values()}:
        in_span = {n: r for n, r in res.items() if r["span"] == span}
        comps.update(compare_to_nulls(in_span))
        # vs_reward within the span and at the method's strength, on the items where the method's and the reward's
        # +-x traces were all parsed
        for name, r in in_span.items():
            reward = next((n for n, q in in_span.items() if method_name(n) == REWARD_ARM and q["x"] == r["x"]), None)
            if reward is None or r["family"] != "method" or not r["n_items"]:
                continue
            arrays = (*per_uid[name], *per_uid[reward])
            sub = [it for it in items if it["uid"] in noop and all(it["uid"] in a for a in arrays)]
            recs = {key: {"y_plus": np.array([p[it["uid"]] for it in sub]), "y_minus": np.array([m[it["uid"]] for it in sub])}
                    for key, (p, m) in ((name, per_uid[name]), (REWARD_ARM, per_uid[reward]))}
            add_reward_differences({name: r}, sub, recs, boot)
    return {"arms": res, "comparisons": comps}


def comparison_rows(comps: dict) -> list[str]:
    """The markdown table of compare_to_nulls: per arm and null family, each statistic's value, |null| 95th percentile,
    rank p and prediction-interval p."""
    L = ["| method | null family | K | meaning: stat / p95 / rank p / PI p | Δlog10 H*: stat / p95 / rank p / PI p |",
         "|---|---|---|---|---|"]
    nan = float("nan")
    for name, by in comps.items():
        for fam, st in by.items():
            m, d = st.get("meaning", {}), st.get("delta_log10_H", {})
            cell = lambda c: (f"{c.get('stat', nan):+.3f} / {c.get('null_p95_abs', nan):.3f} / {c.get('p', nan):.2f} / "
                              f"{c.get('p_pi', nan):.3f}")
            L.append(f"| {name} | {fam} | {m.get('K', d.get('K'))} | {cell(m)} | {cell(d)} |")
    return L


# ------------------------------------------------------------------ primary tests (jared/EvalsInferenceSpec.md D1, D2)

ALPHA = 0.05            # family-wise error rate of the primary tests
PRIMARY_STAT = "meaning"
MIN_EFFECT = 0.0        # logits: the meaning interval's lower end must clear this (bar to agree with Augusto)
REWARD_ARM = "reward"   # the reward-contrast concept control a method must beat (evaluation_design C3, spec A.4)


def strictest_test(arm_comps: dict, stat: str = PRIMARY_STAT) -> dict | None:
    """`stat` against the eligible null family with the largest 95th percentile of |null| (chosen from the null draws
    alone). Descriptive only (the band of effect_cells); the primary test is required_null_test."""
    eligible = {fam: st[stat] for fam, st in arm_comps.items() if stat in st}
    if not eligible:
        return None
    fam = max(eligible, key=lambda f: eligible[f]["null_p95_abs"])
    return {"family": fam, "statistic": stat, **eligible[fam]}


def required_families(name: str, kind: str) -> tuple[str, ...]:
    """The null families a method must beat (evaluation_design section 11.1): a push method the covariance draws (N2)
    and its own label-shuffled refits (N4); a curve its shuffled-horizon curves (no push null is ranked against a
    curve). A generation arm's name may carry its span and strength (caa@horizon=1.6); its refits' family does not."""
    base = method_name(name)
    return (f"shuffled:{base}",) if kind == "target" else ("covariance", f"shuffled:{base}")


def required_null_test(name: str, kind: str, arm_comps: dict, stat: str = PRIMARY_STAT) -> dict:
    """Intersection-union test over the required families: the arm must beat each, so its p is the largest of their
    rank p's and needs no correction across families. Family None (with the reason) if one was not run."""
    need = required_families(name, kind)
    missing = [f for f in need if stat not in arm_comps.get(f, {})]
    if missing:
        return {"family": None, "reason": "not run: " + ", ".join(missing)}
    by = {f: arm_comps[f][stat] for f in need}
    return {"family": " & ".join(need), "statistic": stat, "stat": by[need[0]]["stat"],
            "p": max(t["p"] for t in by.values()), "K": min(t["K"] for t in by.values()),
            "null_p95_abs": max(t["null_p95_abs"] for t in by.values()),
            "by_family": {f: {"p": t["p"], "K": t["K"], "null_p95_abs": t["null_p95_abs"]} for f, t in by.items()}}


def holm_records(records: list[dict], alpha: float = ALPHA) -> list[dict]:
    """Holm-adjusted p (`p_holm`) and the decision at `alpha` for a list of primary tests (each with p and K), plus
    whether K allows any rejection: with m tests, the smallest p must reach alpha / m, and a rank p is never below
    1 / (K + 1), so K >= ceil(m / alpha) - 1 (`k_needed`)."""
    m = len(records)
    if not m:
        return []
    adjusted = nulls.holm([r["p"] for r in records])
    k_needed = int(np.ceil(m / alpha)) - 1
    return [{**r, "p_holm": float(a), "passes": bool(a <= alpha), "m": m, "k_needed": k_needed,
             "k_enough": r["K"] >= k_needed} for r, a in zip(records, adjusted)]


def paired_meaning_difference(items, rec_a, rec_b, B: int, seed: int = 0) -> dict | None:
    """meaning(a) - meaning(b) on the same verification pairs (both arms at +-x on the same items), with a 95% bootstrap
    interval over pairs when B > 0. None without a complete pair."""
    f, nn = pair_index(items)
    if not len(f):
        return None

    def per_pair(rec):
        odd = nulls.odd_even(rec["y_plus"], rec["y_minus"])[0]
        return (odd[f] + odd[nn]) / 2

    d = per_pair(rec_a) - per_pair(rec_b)
    ci = None
    if B:
        means = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
        ci = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return {"diff": float(d.mean()), "ci": ci, "n_pairs": len(d)}


def add_reward_differences(res: dict, items, recs: dict, B: int) -> None:
    """vs_reward on every method arm of `res`: meaning(method) - meaning(reward) on the same items, when the reward
    control was run (recs: arm name -> per-item arrays aligned with items)."""
    if REWARD_ARM not in recs:
        return
    for name, r in res.items():
        if r["family"] == "method" and name in recs and "y_minus" in recs[name]:
            r["vs_reward"] = paired_meaning_difference(items, recs[name], recs[REWARD_ARM], B)


def decide(test: dict, arm: dict, min_effect: float = MIN_EFFECT) -> dict:
    """The pass rule on one Holm-corrected test: beats both null families (Holm p <= alpha), beats the reward control
    (the paired meaning difference's interval above 0) and clears the minimum effect (meaning interval's lower end above
    min_effect). A condition that cannot be checked (reward not run, no intervals) is None and listed in `missing`;
    the method passes only when all three hold."""
    vs_reward = arm.get("vs_reward")
    ci = (arm.get("ci") or {}).get(PRIMARY_STAT)
    checks = {"beats_nulls": test["passes"],
              "beats_reward": None if not vs_reward or vs_reward["ci"] is None else vs_reward["ci"][0] > 0,
              "clears_min_effect": None if ci is None else ci[0] > min_effect}
    return {**test, **checks, "meaning_ci": ci, "vs_reward": vs_reward, "min_effect": min_effect,
            "missing": [k for k, v in checks.items() if v is None],
            "passes": all(v is True for v in checks.values())}


def primary_tests(res: dict, comps: dict, gen: dict | None = None, alpha: float = ALPHA,
                  min_effect: float = MIN_EFFECT, thinking: bool | None = None) -> dict:
    """The primary test of every method (family "method"), Holm-corrected across them, then decide(). A method is read
    on generation (gencheck_results) when the generation check ran it on all its required null families, and on the
    replay otherwise; with thinking on, a replay test is marked provisional (the replay holds the reasoning fixed).
    Untested methods are listed with the reason and not counted in m. Everything else is exploratory."""
    gen = gen or {"arms": {}, "comparisons": {}}
    names = [n for n, r in res.items() if r["family"] == "method"]
    names += [n for n, r in gen["arms"].items() if r["family"] == "method" and n not in names]
    tested, arms, untested = [], {}, {}
    for name in names:
        g = gen["arms"].get(name)
        t = required_null_test(name, g["kind"], gen["comparisons"].get(name, {})) if g else {"family": None}
        readout, arm = "generation", g
        if t["family"] is None and name in res:
            t = required_null_test(name, res[name]["kind"], comps.get(name, {}))
            readout, arm = "replay", res[name]
        if t["family"] is None:
            # nulls are ranked at the arm's strength only, so a family run at another one counts as not run
            untested[name] = {"family": None, "readout": readout,
                              "reason": t["reason"] + ("" if arm["x"] is None else f" at x = {arm['x']:g}")}
            continue
        tested.append({"arm": name, "readout": readout, "provisional": readout == "replay" and bool(thinking), **t})
        arms[name] = arm
    return {**{r["arm"]: decide(r, arms[r["arm"]], min_effect) for r in holm_records(tested, alpha)}, **untested}


# ------------------------------------------------------------------ where the effect sits (D5, descriptive)

CELL_MIN_PAIRS = 5      # a cell's sign is flagged only with at least this many pairs (10 items)


def hd_bin(h_over_d: float | None) -> str:
    """The H/D bins of the plateaus: near clearly correct, near the boundary, far clearly correct; a prompt with no
    stated horizon (no-horizon twins) has its own bin."""
    if h_over_d is None:
        return "no horizon"
    return "H/D < 1/2" if h_over_d < 0.5 else ("H/D > 2" if h_over_d > 2 else "1/2 <= H/D <= 2")


def effect_cells(out: Path, items, y0, res: dict, comps: dict) -> dict:
    """Per method and control: the order-balanced effect (meaning) of each pair, averaged per cell of regime × H/D bin
    × label style, beside the 5th-95th percentile of the same cell over the draws of the arm's strictest eligible null
    family. Report only: no test per cell. A cell is flagged when it has CELL_MIN_PAIRS pairs or more and its sign is
    opposite to the arm's overall meaning."""
    f, nn = pair_index(items)
    if not len(f):
        return {}
    keys = [(items[i]["regime"], hd_bin(items[i]["h_over_far_delay"]), items[i]["label_style"]) for i in f]
    cells = sorted(set(keys))
    members = {c: np.array([k == c for k in keys]) for c in cells}

    def cell_means(rec):
        odd = odd_part(y0, rec)
        meaning = (odd[f] + odd[nn]) / 2
        return {c: float(meaning[m].mean()) for c, m in members.items()}

    out_cells = {}
    for name, r in res.items():
        if r["family"] not in ("method", "control") or name == "curve-snap@0":
            continue
        rec = load_arm(out, name)
        if rec is None or "y_minus" not in rec:
            continue
        own = cell_means(rec)
        t = strictest_test(comps.get(name, {}))
        draws = [cell_means(load_arm(out, n)) for n, q in res.items() if t and q["family"] == t["family"]]
        rows = []
        for c in cells:
            n_pairs = int(members[c].sum())
            band = [float(np.percentile([d[c] for d in draws], q)) for q in (5, 95)] if draws else None
            rows.append({"regime": c[0], "hd_bin": c[1], "label_style": c[2], "n_pairs": n_pairs, "meaning": own[c],
                         "null_band": band, "null_family": t["family"] if t else None,
                         "outside_band": None if band is None else bool(own[c] < band[0] or own[c] > band[1]),
                         "opposite_sign": bool(n_pairs >= CELL_MIN_PAIRS and own[c] * r.get("meaning", 0.0) < 0)})
        out_cells[name] = rows
    return out_cells


# ------------------------------------------------------------------ strength stability (D4, option B)

def strength_stability(out: Path, B: int = 1000, seed: int = 0) -> dict | None:
    """How often the calibration rule picks each strength when the held-out items are resampled. Reads
    calibration_items.npz (replay_eval's calibrate stage): the per-item odd effect at every x of the sweep. Items are
    resampled within each option order, so the order-balanced mean stays defined. The health of each x is kept at
    its full-sample value (the sweep saves label mass as means only). None if the file is missing."""
    path = out / "calibration_items.npz"
    if not path.exists():
        return None
    import replay_eval as rv                  # torch import: only when there is something to bootstrap
    z = np.load(path)
    xs, odd, healthy = z["x"].tolist(), z["odd"], z["healthy"]
    rule_name, target = str(z["rule_name"]), float(z["target_logit"])
    items = [{"near_first": bool(v)} for v in z["near_first"]]
    strata = [np.flatnonzero(z["near_first"]), np.flatnonzero(~z["near_first"])]
    strata = [s for s in strata if len(s)]

    def chosen(idx):
        sub = [items[i] for i in idx]
        # the fields choose_strength reads; "peak" needs the standard error to tell a sign from noise
        rows = [{"x": x, "mean_odd_logit": rv.order_balanced_mean(odd[k, idx], sub),
                 "mean_odd_se": rv.order_balanced_se(odd[k, idx], sub), "healthy": bool(healthy[k])}
                for k, x in enumerate(xs)]
        return rv.choose_strength(rows, rule_name, target)[0]

    full = chosen(np.arange(odd.shape[1]))
    rng = np.random.default_rng(seed)
    picks = [chosen(np.concatenate([rng.choice(s, len(s)) for s in strata])) for _ in range(B)]
    share = {float(x): float(np.mean([p == x for p in picks])) for x in xs}
    full_mean = {float(x): rv.order_balanced_mean(odd[k], items) for k, x in enumerate(xs)}
    # grid values, not interpolations between them
    lo, hi = float(np.percentile(picks, 5, method="lower")), float(np.percentile(picks, 95, method="higher"))
    return {"rule": rule_name, "B": B, "n_items": int(odd.shape[1]), "chosen_x": float(full),
            "share_same_x": share[float(full)], "share_by_x": share, "x_p5": lo, "x_p95": hi,
            "mean_odd_at_x_p5": full_mean.get(lo), "mean_odd_at_x_p95": full_mean.get(hi)}


# ------------------------------------------------------------------ report sections

PRIMARY_NOTE = (f"Primary test (evaluation_design section 11.1): {PRIMARY_STAT} must beat both required null families "
                f"(covariance and the method's label-shuffled refits; a curve: its shuffled curves), so p is the larger "
                f"of the two rank p's, Holm-corrected across the tests listed at α = {ALPHA}; it must beat the reward "
                f"control (the paired interval of meaning − reward's above 0); and its meaning interval's lower end must "
                f"exceed the minimum effect. Read on generation where the generation check ran the method on both null "
                f"families, else on the replay (provisional with thinking on: the replay holds the reasoning fixed). "
                f"Every other p in this report is exploratory and uncorrected. A rank p is never below 1/(K+1), so Holm "
                f"can reject only when K ≥ ceil(m/α) − 1.")
PRIMARY_HEADER = ("| readout | null families (p, K each) | meaning [95%] | − reward [95%] | p | Holm p (m) | passes | "
                  "K enough (needs) |")


def fmt(v, spec="+.3f"):
    return "–" if v is None or not np.isfinite(v) else format(v, spec)


def fmt_ci(v, ci) -> str:
    return fmt(v) + ("" if ci is None else f" [{ci[0]:+.2f}, {ci[1]:+.2f}]")


def primary_cells(t: dict) -> str:
    """The PRIMARY_HEADER cells of one primary test (primary_tests / transfer_primary), as a markdown row tail."""
    if t["family"] is None:
        return f" {t.get('readout', '–')} | – ({t['reason']}) | | | | | not tested | |"
    fams = "; ".join(f"{f}: {fmt(q['p'], '.2f')}, {q['K']}" for f, q in t["by_family"].items())
    r = t["vs_reward"]
    reward = "not run" if r is None else fmt_ci(r["diff"], r["ci"])
    verdict = "yes" if t["passes"] else ("no" if not t["missing"] else "no (unchecked: " + ", ".join(t["missing"]) + ")")
    readout = t["readout"] + (" (provisional)" if t["provisional"] else "")
    return (f" {readout} | {fams} | {fmt_ci(t['stat'], t['meaning_ci'])} | {reward} | {fmt(t['p'], '.3f')} | "
            f"{fmt(t['p_holm'], '.3f')} ({t['m']}) | {verdict} | {'yes' if t['k_enough'] else 'no'} ({t['k_needed']}) |")


def primary_md(primary: dict) -> list[str]:
    L = ["", "## Primary tests", "", PRIMARY_NOTE, "", "| method " + PRIMARY_HEADER, "|---" * 9 + "|"]
    if not primary:
        return L[:-2] + ["No method arms in this run."]
    min_effect = next((t["min_effect"] for t in primary.values() if t["family"]), None)
    if min_effect is not None:
        L[3] += f" Minimum effect here: {min_effect:g} logits."
    return L + [f"| {name} |" + primary_cells(t) for name, t in primary.items()]


def cells_md(cells: dict) -> list[str]:
    if not cells:
        return []
    L = ["", "## Where the effect sits: descriptive, no tests", "",
         "Per pair, the order-balanced effect (meaning, logits); per cell, its mean beside the 5th–95th percentile of the "
         "same cell over the arm's widest null family (largest |null| 95th percentile). `look`: the cell has ≥ "
         f"{CELL_MIN_PAIRS} pairs and the opposite sign to the arm's overall meaning."]
    for name, rows in cells.items():
        fam = rows[0]["null_family"] if rows else None
        L += ["", f"**{name}** (null: {fam or 'none eligible'})", "",
              "| regime | H/D | labels | pairs | meaning | null 5–95% | outside band | look |", "|---|---|---|---|---|---|---|---|"]
        for c in rows:
            band = "–" if c["null_band"] is None else f"[{c['null_band'][0]:+.2f}, {c['null_band'][1]:+.2f}]"
            outside = "–" if c["outside_band"] is None else ("yes" if c["outside_band"] else "no")
            L.append(f"| {c['regime']} | {c['hd_bin']} | {c['label_style']} | {c['n_pairs']} | {fmt(c['meaning'])} | "
                     f"{band} | {outside} | {'look' if c['opposite_sign'] else ''} |")
    return L


def stability_md(st: dict | None, cal: dict) -> list[str]:
    L = ["", "## Strength stability: bootstrap of the calibration choice", ""]
    if st is None:
        why = ("screen.py select chose the strength; its per-item sweep is not saved" if cal.get("fold") is None
               else "calibration_items.npz not found (calibrations made before it was saved)")
        return L + [f"Not available: {why}."]
    share = ", ".join(f"{x:g}: {s:.0%}" for x, s in st["share_by_x"].items())
    return L + [f"Rule `{st['rule']}` on {st['n_items']} held-out items, {st['B']} resamples within option order "
                f"(health of each x kept at its full-sample value). Chosen x = {st['chosen_x']:g}, picked again in "
                f"{st['share_same_x']:.0%} of resamples; 5th–95th percentile of the pick: x = {st['x_p5']:g} "
                f"(mean odd {fmt(st['mean_odd_at_x_p5'])}) to {st['x_p95']:g} (mean odd {fmt(st['mean_odd_at_x_p95'])}).",
                "", f"Share of resamples picking each x: {share}."]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the confidence intervals (0: none)")
    p.add_argument("--min-effect", type=float, default=MIN_EFFECT,
                   help="primary test: the meaning interval's lower end must exceed this many logits")
    a = p.parse_args(argv)
    out = Path(a.out)
    items = [it for it in read_jsonl(out / "items.jsonl") if it["split"] == "verification"]
    base = np.load(out / "arms" / "_none.npz")
    y0 = base["y"]
    logr = np.log10([it["h_over_far_delay"] for it in items])
    loc0, s0 = fit_switch(logr, sigmoid(y0))
    settings = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
    run_args = settings.get("args", {})
    res = arm_results(out, items, y0, boot=a.boot)
    comps = compare_to_nulls(res)
    gen_y = gencheck_results(out, items, boot=a.boot)
    primary = primary_tests(res, comps, gen_y, min_effect=a.min_effect,
                            thinking=settings.get("run", {}).get("thinking"))
    cells = effect_cells(out, items, y0, res, comps)
    stability = strength_stability(out, B=a.boot or 1000)
    cal = json.loads((out / "calibration.json").read_text())
    n0 = json.loads((out / "n0_check.json").read_text()) if (out / "n0_check.json").exists() else {}
    skipped = read_jsonl(out / "skipped.jsonl")
    n_ver_skipped = sum(1 for s in skipped if s["split"] == "verification")
    gen = {}
    gdir = out / "gencheck"
    if gdir.exists():
        for f in sorted(gdir.glob("*.jsonl")):
            rows = read_jsonl(f)
            ok = [r for r in rows if r["parsed"]]
            gen[f.stem] = {"n": len(rows), "samples": len({r.get("sample", 0) for r in rows}), "parsed": len(ok), "p_far": float(np.mean([r["chose_far"] for r in ok])) if ok else None,
                           "hit_cap": sum(r["hit_cap"] for r in rows),
                           "mean_tokens": float(np.mean([r["n_generated"] for r in rows]))}
    n6 = json.loads((out / "n6.json").read_text()) if (out / "n6.json").exists() else None
    agreement = readout_agreement(out, items, y0, partial(load_arm, out), B=a.boot or 1000)
    report = {"n_items": len(items), "n_verification_unreadable": n_ver_skipped, "calibration": cal, "n0": n0,
              "unsteered": {"switch_loc": loc0, "slope": s0, "label_mass": float(base["mass"].mean())},
              "arms": res, "comparisons": comps, "primary": primary, "cells": cells, "strength_stability": stability,
              "gencheck": gen, "gencheck_y": gen_y, "n6": n6, "agreement": agreement}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")

    if cal.get("fold") is not None:
        strength = (f"- Push strength x = {cal['x_push']:g} × typical norm (calibrated on held-out fold {cal['fold']}, "
                    f"target {cal['target_logit']} logit, reached: {cal['reached_target']}); target shift = "
                    f"{cal['x_shift']:g} decades")
    else:                    # screen.py select's calibration: no fold, and x_push is None for a curve winner
        strength = f"- Push strength x = {cal['x_push']} × typical norm; target shift = {cal['x_shift']} decades ({cal.get('rule')})"
    L = ["# Report card (replay readout)", "",
         f"- Verification items readable: {len(items)} (unreadable: {n_ver_skipped}, listed in skipped.jsonl)",
         strength,
         # runs from before --write-span and --tf32 had neither: every token written, no TF32
         f"- Write span: {run_args.get('write_span', 'all')}; TF32: {'on' if run_args.get('tf32') else 'off'}; "
         f"replay weights: {run_args.get('replay_dtype', 'not recorded')}",
         f"- N0: zero edit vs hook-free max |Δy| = {n0.get('max_abs_diff_vs_hook_free')}; unsteered replay matches the "
         f"generated choice on {n0.get('replay_matches_generated_choice', float('nan')):.1%}",
         f"- Unsteered switch point log10(H/D) = {loc0:+.3f}, slope {s0:.2f}, label mass {base['mass'].mean():.3f}", "",
         "## Methods, controls and comparisons", "",
         f"95% intervals: paired bootstrap over verification pairs ({a.boot} resamples)." if a.boot else "No intervals (--boot 0).",
         "",
         "| arm | x | meaning (logit) | letter | even | Δlog10 H* | slope ± | low/high plateau (+x) | label mass ± |",
         "|---|---|---|---|---|---|---|---|---|"]

    def with_ci(r, key, fmt="+.3f"):
        v = r.get(key, float("nan"))
        ci = (r.get("ci") or {}).get(key)
        return f"{v:{fmt}}" + (f" [{ci[0]:{fmt}}, {ci[1]:{fmt}}]" if ci else "")

    for name, r in res.items():
        if r["family"] in REPORTED:
            L.append(f"| {name} | {r['x']:g} | {with_ci(r, 'meaning')} | {with_ci(r, 'letter')} | "
                     f"{with_ci(r, 'even_mean')} | {with_ci(r, 'delta_log10_H')} | {r.get('slope_plus', float('nan')):.2f} / "
                     f"{r.get('slope_minus', float('nan')):.2f} | {r.get('plateau_low_plus', float('nan')):.2f} / "
                     f"{r.get('plateau_high_plus', float('nan')):.2f} | {r.get('label_mass_plus', float('nan')):.3f} / "
                     f"{r.get('label_mass_minus', float('nan')):.3f} |")
    if any(r["family"] == "patch" for r in res.values()):
        source = {"unit": "one unit rung longer (+) or shorter (-) ('7 years' -> '7 decades' / '7 months')",
                  "scale": "10x longer (+) or shorter (-)",
                  "ladder": "one rung up (+) or down (-) the phrase ladder"}.get(run_args.get("patch_source", "scale"))
        L += ["", f"Patch arms (patching.py) use a source prompt whose horizon is {source}. "
              "patch:text rewrites the horizon in the prompt and keeps the reasoning: with the reasoning teacher-"
              "forced it is the most a prompt-side horizon change can do here (2026-11-28, Qwen3-8B, 10x "
              "sources: meaning +0.52, Δlog10 H* 0.00; the fixed reasoning dominates the answer). patch:full replaces the whole "
              "state at the patched tokens."]
    L += primary_md(primary)
    L += ["", "## Against the nulls: exploratory (rank p, uncorrected; |null| 95th percentile; PI p: P(|null| >= stat), "
          "t fit to the null draws)", ""] + comparison_rows(comps)
    L += cells_md(cells)
    L += stability_md(stability, cal)
    if n6:
        L += ["", "## N6: damage-matched draws", "",
              f"Damage = mean next-token KL on {len(n6['neutral_texts'])} neutral texts (mean of ±x); a draw is matched "
              f"within ±{n6['tolerance']:.0%}.", "",
              "| method | x | KL | matched draws | draw strength (median, × typical norm) |", "|---|---|---|---|---|"]
        for m, rec in n6["methods"].items():
            xs = [d["x"] for d in rec["draws"] if d["matched"]]
            L.append(f"| {m} | {rec['x_method']:g} | {rec['kl_method']:.4f} | {len(xs)}/{len(rec['draws'])} | "
                     f"{np.median(xs) if xs else float('nan'):.3g} |")
    if agreement:
        L += ["", "## Readout agreement: generation vs replay (generation-check items)", "",
              "| arm | parsed | items | choice agreement | P(far) generated | P(far) replay |", "|---|---|---|---|---|---|"]
        for k, g in agreement["arms"].items():
            f = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"
            L.append(f"| {k} | {g['n_parsed']} | {g['n_items']} | {f(g['choice_agreement'])} | "
                     f"{f(g['p_far_generated'])} | {f(g['p_far_replay'])} |")
        if agreement["effects"]:
            L += ["", "| ± pair | items | odd ΔP(far) generated [95% CI] | odd ΔP(far) replay | same sign |", "|---|---|---|---|---|"]
            for k, e in agreement["effects"].items():
                ci = e["odd_p_far_generated_ci"]
                L.append(f"| {k} | {e['n_items']} | {e['odd_p_far_generated']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                         f"{e['odd_p_far_replay']:+.3f} | {e['same_sign']} |")
    if gen_y:
        L += ["", "## Generation check: y after the regenerated reasoning (against the regenerated noop)", "",
              "| arm | span | x | items | meaning (logit) | letter | even |", "|---|---|---|---|---|---|---|"]
        for name, r in gen_y["arms"].items():
            L.append(f"| {name} | {r['span']} | {r['x']:g} | {r['n_items']} | {with_ci(r, 'meaning')} | "
                     f"{with_ci(r, 'letter')} | {with_ci(r, 'even_mean')} |")
        L += ["", "Against the nulls of the same form and span (rank p; PI p: prediction interval):", ""] + \
            comparison_rows(gen_y["comparisons"])
    if gen:
        L += ["", "## Generation check (subset)", "", "| arm | samples | parsed | P(far) | hit cap | mean tokens |",
              "|---|---|---|---|---|---|"]
        for k, g in gen.items():
            L.append(f"| {k} | {g['samples']} | {g['parsed']}/{g['n']} | {g['p_far'] if g['p_far'] is None else round(g['p_far'], 2)} | "
                     f"{g['hit_cap']} | {g['mean_tokens']:.0f} |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
