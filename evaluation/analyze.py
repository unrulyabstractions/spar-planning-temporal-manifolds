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

Usage: python analyze.py --out <replay_eval out dir>   -> report.json, report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def arm_stats(items, y0, rec, x):
    out = {}
    yp = rec["y_plus"]
    if "y_minus" in rec:
        ym = rec["y_minus"]
        odd, even = nulls.odd_even(yp, ym)
        even = even - y0
    else:                                    # single-request arm (snap at 0): effect vs unsteered
        odd, even = yp - y0, np.zeros_like(yp)
        ym = None
    out["odd_mean"] = float(odd.mean())
    out["even_mean"] = float(even.mean())
    out["abs_change_mean"] = float(np.abs(yp - y0).mean())
    # C1 split by verification pair
    by = {}
    for n, it in enumerate(items):
        by.setdefault(it["pair_id"], {})["far" if not it["near_first"] else "near"] = n
    pairs = [(d["far"], d["near"]) for d in by.values() if len(d) == 2]
    if pairs:
        f, nn = np.array(pairs).T
        out["meaning"] = float(((odd[f] + odd[nn]) / 2).mean())
        out["letter"] = float(((odd[f] - odd[nn]) / 2).mean())
        out["n_pairs"] = len(pairs)
    # switch point: none without a stated horizon (no-horizon twins)
    if any(it.get("h_over_far_delay") is None for it in items):
        out["delta_log10_H"] = float("nan")
    else:
        out.update(switch_stats(np.log10([it["h_over_far_delay"] for it in items]), y0, yp, ym))
    for tag in ("plus", "minus"):
        if f"mass_{tag}" in rec:
            out[f"label_mass_{tag}"] = float(rec[f"mass_{tag}"].mean())
    return out


def pair_clusters(items) -> list[list[int]]:
    """Item indices grouped by verification pair (the bootstrap's resampling unit)."""
    by = {}
    for n, it in enumerate(items):
        by.setdefault(it["pair_id"], []).append(n)
    return list(by.values())


def bootstrap_ci(items, y0, rec, x, B: int, seed: int = 0, stats=("meaning", "letter", "even_mean", "delta_log10_H")):
    """Percentile 95% intervals of arm_stats over pair-cluster resamples. Same seed = same resamples for every arm."""
    clusters = pair_clusters(items)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in stats}
    for _ in range(B):
        pick = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([clusters[c] for c in pick])
        sub_items = [dict(items[i], pair_id=f"{items[i]['pair_id']}#{j}") for j, c in enumerate(pick) for i in clusters[c]]
        r = arm_stats(sub_items, y0[idx], {k: v[idx] for k, v in rec.items()}, x)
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


def arm_results(out: Path, items, y0, keep=None, boot: int = 0) -> dict:
    """arm_stats of every arm in arms.jsonl with saved results, on the items where the boolean mask `keep` is True
    (all items when None). boot > 0 adds 95% bootstrap intervals (`ci`) to the reported arms."""
    if keep is not None:
        items = [it for it, k in zip(items, keep) if k]
        y0 = y0[keep]
    res = {}
    for arm in read_jsonl(out / "arms.jsonl"):
        path = out / "arms" / (hashlib.sha1(arm["arm"].encode()).hexdigest()[:12] + ".npz")
        if path.exists():
            rec = dict(np.load(path))
            if keep is not None:
                rec = {k: v[keep] for k, v in rec.items()}
            res[arm["arm"]] = {**arm, **arm_stats(items, y0, rec, arm["x"])}
            if boot and arm["family"] in REPORTED:
                res[arm["arm"]]["ci"] = bootstrap_ci(items, y0, rec, arm["x"], boot)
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
    res = {}
    for name, rows in traces.items():
        base = name[:-1]
        if not name.endswith("+") or f"{base}-" not in traces:
            continue
        plus, minus = y_by_uid(rows), y_by_uid(traces[f"{base}-"])
        sub = [it for it in items if it["uid"] in noop and it["uid"] in plus and it["uid"] in minus]
        uids = [it["uid"] for it in sub]
        y0, rec = np.array([noop[u] for u in uids]), {"y_plus": np.array([plus[u] for u in uids]),
                                                      "y_minus": np.array([minus[u] for u in uids])}
        arm = {k: rows[0][k] for k in ("family", "kind", "k", "span", "x")}
        if not sub:                          # natural_only on an arm whose every trace was forced: nothing to score
            res[base] = {"arm": base, **arm, "n_items": 0}
            continue
        res[base] = {"arm": base, **arm, "n_items": len(sub), **arm_stats(sub, y0, rec, arm["x"])}
        if boot and arm["family"] in REPORTED:
            res[base]["ci"] = bootstrap_ci(sub, y0, rec, arm["x"], boot, stats=("meaning", "letter", "even_mean"))
    comps = {}
    for span in {r["span"] for r in res.values()}:
        comps.update(compare_to_nulls({n: r for n, r in res.items() if r["span"] == span}))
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


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the confidence intervals (0: none)")
    a = p.parse_args(argv)
    out = Path(a.out)
    items = [it for it in read_jsonl(out / "items.jsonl") if it["split"] == "verification"]
    base = np.load(out / "arms" / "_none.npz")
    y0 = base["y"]
    logr = np.log10([it["h_over_far_delay"] for it in items])
    loc0, s0 = fit_switch(logr, sigmoid(y0))

    def arm_file(name):
        path = out / "arms" / (hashlib.sha1(name.encode()).hexdigest()[:12] + ".npz")
        return dict(np.load(path)) if path.exists() else None

    res = arm_results(out, items, y0, boot=a.boot)
    comps = compare_to_nulls(res)
    cal = json.loads((out / "calibration.json").read_text())
    n0 = json.loads((out / "n0_check.json").read_text()) if (out / "n0_check.json").exists() else {}
    run_args = json.loads((out / "settings.json").read_text())["args"] if (out / "settings.json").exists() else {}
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
    agreement = readout_agreement(out, items, y0, arm_file, B=a.boot or 1000)
    gen_y = gencheck_results(out, items, boot=a.boot)
    report = {"n_items": len(items), "n_verification_unreadable": n_ver_skipped, "calibration": cal, "n0": n0,
              "unsteered": {"switch_loc": loc0, "slope": s0, "label_mass": float(base["mass"].mean())},
              "arms": res, "comparisons": comps, "gencheck": gen, "gencheck_y": gen_y, "n6": n6,
              "agreement": agreement}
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
        L += ["", "Patch arms (patching.py) use a source prompt whose horizon is 10x longer (+) or shorter (-). "
              "patch:text rewrites the horizon in the prompt and keeps the reasoning: with the reasoning teacher-"
              "forced it is the most a prompt-side horizon change can do here (2026-11-28, Qwen3-8B: meaning "
              "+0.52, Δlog10 H* 0.00; the fixed reasoning dominates the answer). patch:full replaces the whole "
              "state at the patched tokens."]
    L += ["", "## Against the nulls (rank p; |null| 95th percentile; PI p: P(|null| >= stat), t fit to the null draws)",
          ""] + comparison_rows(comps)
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
