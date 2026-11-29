"""Score the experiments of PLAN2.md (8 to 11). CPU only; reads what gpu_run.py wrote.

    cd steering && .venv/bin/python evidence/analyze2.py [--gemma DIR] [--templates DIR ...] [--models DIR ...]

Sections are skipped when their rows are absent. Writes results/gpu2_summary.json.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

FITTED = ("caa", "caa_near_only", "probe", "probe_adj")
DEEP = 0.25


def pct(v: float) -> str:
    return "  n/a" if v != v else f"{100 * v:5.1f}%"


class Run:
    def __init__(self, d: Path, y0_arm: str = "unsteered"):
        self.dir = d
        self.items = C.read_jsonl(d / "items.jsonl")
        self.R = C.read_jsonl(d / "readout.jsonl")
        self.G = {(r["arm"], r["layer"]): r["replies"] for r in C.read_jsonl(d / "generation.jsonl")}
        self.metas = {f.name: json.loads(f.read_text()) for f in sorted(d.glob("meta*.json"))}
        it = self.items
        self.N = len(it)
        self.l = np.array([q["l"] for q in it])
        self.high = np.array([q["rstar"] >= C.HIGH_RETURN for q in it])
        self.sel = np.array([q["selection_half"] for q in it])
        self.rep = ~self.sel
        self.pair = [q["pair_id"] for q in it]
        # y0_arm: the unsteered readout of the process that ran the arms being scored (gpu_run.py --meta-out writes
        # "unsteered:<stem>"); a different machine can flip a near-tie
        self.y0_arm = y0_arm if any(r["exp"] == "0" and r["arm"] == y0_arm for r in self.R) else "unsteered"
        self.y0 = self.get("0", self.y0_arm)
        self.model = next(iter(self.metas.values()))["model"]["model_id"]

    def meta_with(self, key: str) -> dict:
        return next(m for m in self.metas.values() if key in m)

    def has(self, exp: str) -> bool:
        return any(r["exp"] == exp for r in self.R)

    def get(self, exp, arm, layer=None, where="", x=None):
        rows = [r for r in self.R if r["exp"] == exp and r["arm"] == arm and r["layer"] == layer and r["where"] == where
                and (x is None or abs(r["x"] - x) < 1e-9)]
        if len(rows) != 1:
            raise KeyError(f"{len(rows)} rows for {(exp, arm, layer, where, x)} in {self.dir.name}")
        return np.array([np.nan if v is None else v for v in rows[0]["y"]], float)

    def switch(self, y, keep) -> float:
        k = keep & ~np.isnan(y)
        return C.fit4(self.l[k], (y[k] > 0).astype(float))["loc"]

    def deep(self, y, keep) -> tuple[float, float]:
        k = keep & ~np.isnan(y)
        lo, hi = k & (self.l <= -DEEP), k & (self.l >= DEEP)
        return float((y[lo] > 0).mean()) if lo.any() else np.nan, float((y[hi] > 0).mean()) if hi.any() else np.nan

    def deep_change(self, ys, keep) -> float:
        """Largest change of a deep-side far share against unsteered, over the readouts in ys."""
        base = self.deep(self.y0, keep)
        return float(np.nanmax([abs(a - b) for y in ys for a, b in zip(self.deep(y, keep), base)]))

    def D(self, yp, ym, keep) -> float:
        return self.switch(yp, keep) - self.switch(ym, keep)

    def text_shift(self, keep):
        """D and deep-side change of rewriting the horizon by +0.2 / -0.2 decades in the text (experiment 3's donors)."""
        yp, ym = self.get("0", "donor_prompt:shiftp"), self.get("0", "donor_prompt:shiftm")
        k = keep & ~np.isnan(yp) & ~np.isnan(ym)
        return self.D(yp, ym, k), self.deep_change([yp, ym], k), int(k.sum())


def exp8(run: Run, out: dict) -> None:
    rows = [r for r in run.R if r["exp"] == "8"]
    layers = sorted({r["layer"] for r in rows})
    strengths = sorted({abs(r["x"]) for r in rows if r["arm"] in FITTED})
    rand = sorted({r["arm"] for r in rows if r["arm"].startswith("random")})
    rand_x = sorted({abs(r["x"]) for r in rows if r["arm"].startswith("random")})
    hs, hr, ha = run.high & run.sel, run.high & run.rep, run.high
    print(f"\n== Experiment 8: fine strength sweep at the last horizon token ({run.model}); layers {layers}")
    t = run.text_shift(hr)
    print(f"reference, text rewrite by +0.2 / -0.2 decades, report half: D = {t[0]:+.3f}, deep-side change {pct(t[1])} (n={t[2]})")
    print(f"unsteered: switch {run.switch(run.y0, ha):+.3f} (all high-return), {run.switch(run.y0, hs):+.3f} (selection), "
          f"{run.switch(run.y0, hr):+.3f} (report); deep-side far shares {pct(run.deep(run.y0, ha)[0])} / {pct(run.deep(run.y0, ha)[1])}")
    print("D = switch(+x) - switch(-x) on high-return prompts; deep = largest change of a deep-side far share (|l| >= 0.25)")
    print("layer direction         x      D sel   deep sel |   D rep   deep rep |   D all   deep all | far share +x / -x (all high-return)")
    table = {}
    for layer in layers:
        for name in FITTED + ("choice",):
            for s in strengths:
                yp, ym = run.get("8", name, layer, "last", s), run.get("8", name, layer, "last", -s)
                rec = {h: (run.D(yp, ym, k), run.deep_change([yp, ym], k)) for h, k in (("sel", hs), ("rep", hr), ("all", ha))}
                table[(layer, name, s)] = rec
                print(f"{layer:5d} {name:14s} {s:7.4f}  {rec['sel'][0]:+.3f}  {pct(rec['sel'][1])}   | {rec['rep'][0]:+.3f}  {pct(rec['rep'][1])}   | "
                      f"{rec['all'][0]:+.3f}  {pct(rec['all'][1])}   | {pct((yp[ha] > 0).mean())} / {pct((ym[ha] > 0).mean())}")
    null = {}
    for layer in layers:
        for s in rand_x:
            v = [(run.D(run.get("8", a, layer, "last", s), run.get("8", a, layer, "last", -s), hr),
                  run.deep_change([run.get("8", a, layer, "last", s), run.get("8", a, layer, "last", -s)], hr)) for a in rand]
            null[(layer, s)] = v
            print(f"random directions, layer {layer}, x {s}: |D| on the report half: largest {max(abs(a) for a, _ in v):.3f}, "
                  f"median {np.median([abs(a) for a, _ in v]):.3f}; largest deep-side change {pct(max(b for _, b in v))} (K={len(v)})")

    def verdict(name_pool):
        ok = {k: v for k, v in table.items() if k[1] in name_pool and v["sel"][1] <= 0.10}
        if not ok:
            return None, "against (no arm keeps the deep-side shares within 10 points on the selection half)"
        key = max(ok, key=lambda k: abs(ok[k]["sel"][0]))
        layer, name, s = key
        d, dc = table[key]["rep"]
        sx = min([q for q in rand_x if q >= s] or [max(rand_x)])
        above = sum(abs(d) > abs(a) for a, _ in null[(layer, sx)])
        if abs(d) >= 0.15 and dc <= 0.10 and above == len(rand):
            v = "supports"
        elif abs(d) < 0.075 or dc > 0.20:
            v = "against"
        else:
            v = "undecided"
        return key, (f"{name} at layer {layer}, x {s}: selection half D {table[key]['sel'][0]:+.3f}; report half D {d:+.3f}, deep-side "
                     f"change {pct(dc)}, |D| above {above} of {len(rand)} random directions (x {sx})  -> {v.upper()}")

    kf, vf = verdict(FITTED)
    kc, vc = verdict(("choice",))
    print("RULE, fitted directions: " + vf)
    print("the same measure for the choice direction (general-push control): " + vc)
    if kf and kc and "SUPPORTS" in vf and "SUPPORTS" in vc:
        print("NOTE: choice also passes, so the measure does not separate a shift from a push: the verdict is UNDECIDED.")
    out["exp8"] = {"table": {f"{a}|{b}|{c}": v for (a, b, c), v in table.items()}, "fitted": vf, "choice": vc,
                   "null": {f"{a}|{b}": v for (a, b), v in null.items()}, "text_shift_report": t}


def exp9(run: Run, out: dict, E: str = "9", scored: bool = True) -> None:
    """E: the experiment label ("9"; "9z" without the target l_t = 0; "9a" with absolute targets). The rules of
    PLAN2.md are scored for "9" only; the others are exploratory (amendment 1)."""
    m = run.meta_with(f"exp{E}")[f"exp{E}"]
    layers, targets, L = m["layers"], m["targets"], m["rule_layer"]
    absolute = m.get("absolute", False)
    hs, hr = run.high & run.sel, run.high & run.rep
    d_log = np.log10(np.array([it["d_far"] for it in run.items])) if absolute else np.zeros(run.N)
    print(f"\n== Experiment {E}: the curve by replacement at the last horizon token ({run.model}, {run.dir.name}); layers {layers}, "
          f"rule layer {L}; targets: {'absolute log10(years)' if absolute else 'l_t'} {targets[0]:+.1f} to {targets[-1]:+.1f}"
          f"{'' if 0.0 in targets or absolute else ', without 0'}")
    print(f"gate: {m['gate']}; centroids from {m['n_centroid_prompts']} selection-half prompts; largest rewrite error {m['max_rewrite_l_error']:.4f} decades")
    for layer in layers:
        q = m[f"L{layer}"]
        print(f"layer {layer}: centroid norm {q['centroid_norm']:.1f}; share of centroid variance on PCs 1-4 "
              f"{[round(v, 3) for v in q['pc_variance_share'][:4]]}; adjacent centroid distances {[round(v, 1) for v in q['adjacent_centroid_distance']]}")

    have = {(r["arm"], r["layer"], round(r["x"], 4)) for r in run.R if r["exp"] == E}

    def ts_of(arm, layer):
        return [t for t in targets if arm is None or (arm, layer, round(t, 4)) in have]

    def pairs(arm, layer, keep, ts=None, w=None):
        """(effective l, far chosen, weight) over all (prompt in keep, target) pairs; arm None = the unedited prompt."""
        le, far, ww = [], [], []
        for t in (ts_of(arm, layer) if ts is None else ts):
            y = run.y0 if arm is None else run.get(E, arm, layer, "last" if layer is not None else "", t)
            le += list((t - d_log)[keep])
            far += list((y > 0)[keep])
            ww += list((np.ones(run.N) if w is None else w)[keep])
        return np.array(le), np.array(far, float), np.array(ww)

    def follow(arm, layer, keep, ts=None, w=None):
        le, far, ww = pairs(arm, layer, keep, ts, w)
        k = np.abs(le) >= 0.2 - 1e-9
        return float((((far == 1) == (le > 0))[k] * ww[k]).sum() / ww[k].sum())

    def compare(a, b, layer):
        """follow(a) - follow(b) on the targets both have, report half, with a pair-bootstrap interval."""
        ts = [t for t in ts_of(a, layer) if t in ts_of(b, layer)]
        d = follow(a, layer, hr, ts) - follow(b, layer, hr, ts)
        boots = []
        for idx in C.pair_bootstrap(run.pair, 200, seed=14):
            w = np.bincount(idx, minlength=run.N).astype(float)
            boots.append(follow(a, layer, hr, ts, w) - follow(b, layer, hr, ts, w))
        return d, C.interval(boots), follow(a, layer, hr, ts), follow(b, layer, hr, ts), len(ts)

    def pooled(arm, layer):
        le, far, _ = pairs(arm, layer, hr)
        f = C.fit4(le, far)
        return f"switch {f['loc']:+.3f}, plateaus {f['lo']:.2f} / {f['hi']:.2f}"

    none = {h: follow(None, None, k) for h, k in (("sel", hs), ("rep", hr))}
    shown = [t for t in targets if abs(t - round(t * 5) / 5) < 1e-9] if absolute else targets     # every 0.2 if absolute
    res = {}
    for layer in layers:
        print(f"\nlayer {layer}: far share on report-half high-return prompts (n={int(hr.sum())}) after the edit, by target")
        print("target    " + " ".join(f"{t:+5.1f}" for t in shown) + "   | follows target, |effective l| >= 0.2: report (selection)   recovered | pooled fit")
        text = (follow("text", None, hr), follow("text", None, hs))
        print("text      " + " ".join(f"{100 * (run.get(E, 'text', None, '', t)[hr] > 0).mean():5.0f}" for t in shown) +
              f"   | {pct(text[0])} ({pct(text[1])})           | {pooled('text', None)}")
        own = follow("own", layer, hr)
        extra = [a for a in ("loo", "loo2", "fitline", "chord", "lineto", "sub1", "sub2", "sub8") if ts_of(a, layer)]
        for arm in ["own", "replace", "moveto", "sub4"] + extra:
            f, fs = follow(arm, layer, hr), follow(arm, layer, hs)
            own_same = follow("own", layer, hr, ts_of(arm, layer))
            none_same = follow(None, None, hr, ts_of(arm, layer))
            rec = (f - none_same) / (own_same - none_same) if own_same > none_same else np.nan
            res[(layer, arm)] = {"follow_report": f, "follow_selection": fs, "recovered_of_own": rec}
            print(f"{arm:9s} " + " ".join(f"{100 * (run.get(E, arm, layer, 'last', t)[hr] > 0).mean():5.0f}" if t in ts_of(arm, layer) else "    -"
                                           for t in shown) + f"   | {pct(f)} ({pct(fs)})   {rec:5.2f}   | {pooled(arm, layer)}")
        if extra:
            q = m[f"L{layer}"]
            print(f"  share of centroid variance off the fitted straight line: {q.get('line_residual_share', float('nan')):.3f}; a left-out centroid's "
                  f"distance from its neighbours' midpoint, in units of half the neighbours' distance: median {np.median(q.get('loo_error_over_step', [np.nan])):.2f}")
            for a, b, what in (("replace", "loo", "rule 1, interpolation"), ("replace", "loo2", "interpolation over 0.4 decades"),
                               ("replace", "fitline", "rule 2, curve against the fitted line"), ("replace", "chord", "curve against the end-to-end chord"),
                               ("moveto", "lineto", "rule 3, curve displacement against line displacement")):
                d, (lo, hi), fa, fb, nt = compare(a, b, layer)
                res[(layer, f"{a}-{b}")] = {"diff": d, "ci": (lo, hi), "a": fa, "b": fb}
                print(f"  {what}: {a} {pct(fa)} against {b} {pct(fb)} on {nt} targets: difference {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        print(f"unedited prompts follow the targets on {pct(none['rep'])} (the no-effect level); text rewrite {pct(text[0])}")
        if ts_of("lineto_m", layer):
            d, (lo, hi), fa, fb, nt = compare("moveto", "lineto_m", layer)
            rnd = [follow(f"randto{j}", layer, hr) for j in range(9)]
            shf = [follow(f"shufto{j}", layer, hr) for j in range(9)]
            q = m[f"L{layer}"]
            v5 = ("holds" if d >= 0.10 and lo > 0 and fa > max(rnd + shf) else "not shown" if abs(d) < 0.05 else "undecided")
            res[(layer, "controls")] = {"moveto": fa, "lineto_m": fb, "diff": d, "ci": (lo, hi), "random": rnd, "shuffled": shf, "verdict": v5}
            print(f"  controls (round 5): mean displacement norm {np.mean(list(q.get('moveto_mean_norm_by_target', {0: float('nan')}).values())):.1f} (the plain line's: {q.get('lineto_mean_norm', float('nan')):.1f})")
            print(f"  moveto {pct(fa)}; size-matched line {pct(fb)} (plain line {pct(follow('lineto', layer, hr)) if ts_of('lineto', layer) else 'n/a'}); difference {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            print(f"  size-matched random directions: " + " ".join(f"{100 * v:.0f}" for v in rnd) + f"; shuffled curves: " + " ".join(f"{100 * v:.0f}" for v in shf))
            print(f"  RULE (experiment 15): H2 in displacement form {v5.upper()}")
        if absolute:
            # Added after seeing experiment 15 (not part of any rule). A displacement is signed toward the target, so
            # a general push could also "follow". Split the (prompt, target) pairs: crossing = the target lies on the
            # other side of the far delay from the prompt's own horizon (the answer should flip); same side = it
            # should not. A push flips same-side pairs that move toward the boundary; a horizon edit does not.
            print("  split of the pairs with |effective l| >= 0.2 and |own l| >= 0.05 (post hoc): crossing pairs that follow / same-side pairs that keep their side")
            split = {}
            for arm in ["text", "own", "replace", "moveto", "lineto_m", "lineto", "fitline", "randto0", "shufto0"]:
                lay_ = None if arm == "text" else layer
                if not ts_of(arm, lay_):
                    continue
                cr, st = [], []
                for t in ts_of(arm, lay_):
                    y = run.get(E, arm, lay_, "" if arm == "text" else "last", t)
                    eff = t - d_log
                    k = hr & (np.abs(eff) >= 0.2 - 1e-9) & (np.abs(run.l) >= 0.05)
                    cr += list(((y > 0) == (eff > 0))[k & ((eff > 0) != (run.l > 0))])
                    st += list(((y > 0) == (eff > 0))[k & ((eff > 0) == (run.l > 0))])
                split[arm] = (float(np.mean(cr)), len(cr), float(np.mean(st)), len(st))
                print(f"    {arm:9s} {pct(split[arm][0])} (n={len(cr)}) / {pct(split[arm][2])} (n={len(st)})")
            res[(layer, "split")] = split
    best = max(res[(L, "replace")]["recovered_of_own"], res[(L, "moveto")]["recovered_of_own"])
    v1 = "supports" if best >= 0.8 else "against" if best < 0.25 else "undecided"
    v1 = v1 if E == "9" else f"exploratory ({v1} by rule 1's thresholds)"
    v1 = v1 if scored else f"not scored: this model's precondition is not met ({v1} by the thresholds)"
    print(f"\n{'RULE 1' if E == '9' else 'as rule 1'} at layer {L}: replace recovers {res[(L, 'replace')]['recovered_of_own']:.2f} and moveto "
          f"{res[(L, 'moveto')]['recovered_of_own']:.2f} of the per-prompt patch's effect  -> {v1.upper()}")

    t = run.text_shift(hr)
    print(f"\nshifts: D = switch(+d) - switch(-d) on report-half high-return prompts; text rewrite by +-0.2: D {t[0]:+.3f}, deep-side change {pct(t[1])}")
    print("layer  d     curve: D   deep   edit norm |  line: D   deep   edit norm | D(curve) - D(line), 95% interval")
    shift = {}
    for layer in layers:
        for d in (0.1, 0.2, 0.3):
            ys = {a: (run.get(E, a, layer, "last", d), run.get(E, a, layer, "last", -d)) for a in ("curve", "line")}
            Dc, Dl = run.D(*ys["curve"], hr), run.D(*ys["line"], hr)
            idx = np.flatnonzero(hr)
            boots = []
            for b in C.pair_bootstrap([run.pair[i] for i in idx], 300, seed=9):
                k = idx[b]
                f = lambda y: C.fit4(run.l[k], (y[k] > 0).astype(float))["loc"]
                boots.append((f(ys["curve"][0]) - f(ys["curve"][1])) - (f(ys["line"][0]) - f(ys["line"][1])))
            lo, hi = C.interval(boots)
            norms = m[f"L{layer}"]["mean_edit_norm"]
            shift[(layer, d)] = {"curve": (Dc, run.deep_change(ys["curve"], hr)), "line": (Dl, run.deep_change(ys["line"], hr)), "diff_ci": (lo, hi)}
            print(f"{layer:5d} {d:3.1f}   {Dc:+.3f}  {pct(shift[(layer, d)]['curve'][1])}  {norms[f'curve:{d:+.1f}']:7.2f}   | "
                  f"{Dl:+.3f}  {pct(shift[(layer, d)]['line'][1])}  {norms[f'line:{d:+.1f}']:7.2f}   | {Dc - Dl:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    shuf = sorted({r["arm"] for r in run.R if r["exp"] == E and r["arm"].startswith("shuffle")})
    nullD = [run.D(run.get(E, a, L, "last", 0.2), run.get(E, a, L, "last", -0.2), hr) for a in shuf]
    Dc, dc = shift[(L, 0.2)]["curve"]
    above = sum(abs(Dc) > abs(a) for a in nullD)
    if Dc < 0 and abs(Dc) >= 0.5 * abs(t[0]) and dc <= 0.10 and above == len(shuf):
        v2 = "supports"
    elif abs(Dc) < 0.075 or dc > 0.20:
        v2 = "against"
    else:
        v2 = "undecided"
    print(f"shuffled curves at layer {L}, d 0.2: |D| largest {max(map(abs, nullD)):.3f}, median {np.median(np.abs(nullD)):.3f} (K={len(shuf)})")
    v2 = v2 if E == "9" else f"exploratory ({v2} by rule 2's thresholds)"
    v2 = v2 if scored else f"not scored: this model's precondition is not met ({v2} by the thresholds)"
    print(f"{'RULE 2' if E == '9' else 'as rule 2'} at layer {L}: curve shift +-0.2: D {Dc:+.3f} against the text's {t[0]:+.3f}; deep-side change {pct(dc)}; "
          f"|D| above {above} of {len(shuf)} shuffled curves  -> {v2.upper()}")
    for (arm, layer), replies in run.G.items():
        if arm.startswith("9:") and E == "9":
            kind, d = arm.split(":")[1], float(arm.split(":")[2])
            y = run.get(E, kind, layer, "last", d)
            ok = [n for n in range(run.N) if replies[n] and replies[n]["choice"]]
            same = sum((y[n] > 0) == (replies[n]["choice"] == "far") for n in ok)
            print(f"generation check, {kind} {d:+.1f} at layer {layer}: parsed {len(ok)} of {run.N}; generated choice = readout sign on {same}")
    out.setdefault(f"exp{E}", {})[run.dir.name] = {
        "rule_layer": L, "rule1": v1, "rule2": v2, "follow": {f"{a}|{b}": v for (a, b), v in res.items()},
        "shift": {f"{a}|{b}": v for (a, b), v in shift.items()}, "shuffle_D": nullD, "text_shift_report": t, "no_effect_level": none}


def exp3(run: Run, out: dict, label: str, by_phrasing: bool = False) -> None:
    hr = run.high & run.rep
    base = run.G[("unsteered", None)]
    chose = np.array([np.nan if not r or r["choice"] is None else float(r["choice"] == "far") for r in base])
    up, down = run.high & (run.l >= 0.1) & ~np.isnan(chose), run.high & (run.l <= -0.1) & ~np.isnan(chose)
    gap = float(chose[up].mean() - chose[down].mean())
    agree = np.mean([(run.y0[n] > 0) == (chose[n] == 1) for n in range(run.N) if not np.isnan(chose[n])])
    print(f"\n== Experiment 3 on {label} ({run.model}, {run.dir.name})")
    print(f"unsteered generation: parsed {int((~np.isnan(chose)).sum())} of {run.N}; far share on high-return prompts with l >= 0.1: "
          f"{pct(chose[up].mean())} (n={int(up.sum())}), with l <= -0.1: {pct(chose[down].mean())} (n={int(down.sum())}); gap {100 * gap:.1f} points; "
          f"readout agrees with generation on {pct(agree)}")
    pre = gap >= 0.5
    print(f"PRECONDITION (gap >= 50 points; one opening in >= 90% of replies is enforced by gpu_run.py): {'met' if pre else 'NOT MET'}")
    dm = run.get("0", "donor_prompt:mirror")
    valid = run.high & ~np.isnan(dm) & ((dm > 0) != (run.y0 > 0))
    has = run.high & ~np.isnan(dm)
    layers = sorted({r["layer"] for r in run.R if r["exp"] == "3" and r["arm"] == "mirror" and r["where"] == "all" and r["x"] == 1.0})
    nL = run.meta_with("n_layers")["n_layers"]
    print(f"mirror donor prompt reads the other way on {int(valid.sum())} of {int(has.sum())} high-return prompts with a donor")
    prof = {}
    for layer in layers:
        y = run.get("3", "mirror", layer, "all", 1.0)
        prof[layer] = float(((y > 0) == (dm > 0))[valid & run.rep].mean())
    n_rep = int((valid & run.rep).sum())
    print(f"share following the donor, report half (n={n_rep}), by layer: " + " ".join(f"{k}:{100 * v:.0f}" for k, v in prof.items()))
    best = max(prof.values())
    window = [k for k, v in prof.items() if v >= 0.8]
    last = max(window) if window else None
    zero = min((k for k, v in prof.items() if v <= 0.05 and (last is None or k > last)), default=None)
    v = "not scored" if not pre else "supports" if best >= 0.8 else "against"
    print(f"RULE: best layer share {pct(best)}; layers at 80% or more: {window[0] if window else '-'} to {last} of {nL} "
          f"(to {last / nL:.2f} of depth); first layer at 5% or less after that: {zero}  -> {v.upper()}" if window else
          f"RULE: best layer share {pct(best)}; no layer reaches 80%  -> {v.upper()}")
    grid = sorted({r["layer"] for r in run.R if r["exp"] == "3" and r["arm"] == "same"})
    print("layer: mirror all / last token / number tokens; same-side sign change (report half)")
    for layer in grid:
        row = [float(((run.get("3", "mirror", layer, w, 1.0) > 0) == (dm > 0))[valid & run.rep].mean()) for w in ("all", "last", "number")]
        ys = run.get("3", "same", layer, "all", 1.0)
        k = hr & ~np.isnan(ys)
        print(f"{layer:5d}: {pct(row[0])} / {pct(row[1])} / {pct(row[2])}; {pct(((ys > 0) != (run.y0 > 0))[k].mean())} (n={int(k.sum())})")
    ds = run.get("0", "donor_prompt:same")
    k = hr & ~np.isnan(ds)
    print(f"the same-side donor PROMPT changes the sign on {pct(((ds > 0) != (run.y0 > 0))[k].mean())} (n={int(k.sum())})")
    gen = {}
    for (arm, layer), replies in sorted(run.G.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        if arm != "mirror":
            continue
        y = run.get("3", "mirror", layer, "all", 1.0)
        ok = [n for n in np.flatnonzero(valid) if replies[n] and replies[n]["choice"]]
        g = np.mean([(replies[n]["choice"] == "far") == (dm[n] > 0) for n in ok])
        r = np.mean([(y[n] > 0) == (dm[n] > 0) for n in ok])
        gen[layer] = (float(g), float(r))
        print(f"generation, mirror patch at layer {layer}: follows the donor on {pct(g)} generated, {pct(r)} by readout (n={len(ok)})")
    if gen:
        worst = max(abs(a - b) for a, b in gen.values())
        print(f"RULE (experiment 4, amended): largest difference between generation and readout {100 * worst:.1f} points  -> "
              f"{'SUPPORTS' if worst <= 0.10 else 'AGAINST'}")
    if by_phrasing:
        bank = C.bank()
        ph = np.array([bank[it["uid"]]["phrasing_id"] for it in run.items])
        for layer in (13, 26):
            if layer in layers:
                y = run.get("3", "mirror", layer, "all", 1.0)
                print(f"by CONSTRAINT phrasing, layer {layer}, all valid prompts: " + "; ".join(
                    f"phrasing {q}: {pct(((y > 0) == (dm > 0))[valid & (ph == q)].mean())} (n={int((valid & (ph == q)).sum())})" for q in sorted(set(ph))))
    out.setdefault("exp3", {})[run.dir.name] = {"precondition_gap": gap, "profile_report": prof, "verdict": v, "generation": gen,
                                                "n_layers": nL, "n_report": n_rep}


def return_threshold(run: Run, out: dict, layers) -> None:
    rstar = np.array([it["rstar"] for it in run.items])
    low = rstar < C.LOW_RETURN
    dm = run.get("0", "donor_prompt:mirror")
    ok = ~np.isnan(dm)
    print(f"return-threshold check ({run.dir.name}): far share under the mirror patch; low-return = implied return under 7% (n={int((low & ok).sum())})")
    res = {}
    for label, k in (("low-return, l < 0 (patched so that far fits)", low & ok & (run.l < 0)),
                     ("low-return, l > 0 (patched so that far does not fit)", low & ok & (run.l > 0)),
                     ("high-return, l < 0 (patched so that far fits)", run.high & ok & (run.l < 0))):
        line = f"  {label}: n={int(k.sum())}; unsteered {pct((run.y0[k] > 0).mean())}, donor prompt {pct((dm[k] > 0).mean())}"
        res[label] = {"n": int(k.sum()), "unsteered": float((run.y0[k] > 0).mean()), "donor_prompt": float((dm[k] > 0).mean())}
        for layer in layers:
            y = run.get("3", "mirror", layer, "all", 1.0)
            line += f", patch at layer {layer} {pct((y[k] > 0).mean())}"
            res[label][f"patch_L{layer}"] = float((y[k] > 0).mean())
        print(line)
    out.setdefault("return_threshold", {})[run.dir.name] = res


def exp12(run: Run, out: dict) -> None:
    m = run.meta_with("exp12")["exp12"]
    hi = run.high
    print(f"\n== Experiment 12: interpolation between two horizons' activations, all horizon tokens ({run.model}, {run.dir.name})")

    def curve(arm, layer, name, keep):
        xs = [0.0] + m["x"]
        ys = []
        for x in xs:
            if arm == "text" or x == 0.0:
                y = run.get("12", f"text:{name}", None, "", x)
            else:
                y = run.get("12", f"chord:{name}", layer, "all", x)
            ys.append(y)
        k = keep & ~np.isnan(np.stack(ys)).any(0)
        return np.array(xs), np.array([(y[k] > 0).mean() for y in ys]), k

    def xstar(xs, share):
        half = 0.5 * (share[0] + share[-1])
        for i in range(len(xs) - 1):
            a, b = share[i], share[i + 1]
            if (a - half) * (b - half) <= 0 and a != b:
                return float(xs[i] + (half - a) / (b - a) * (xs[i + 1] - xs[i]))
        return float("nan")

    def gap(arm, layer, idx=None):
        v = {}
        for la, lb in ((-0.5, 0.1), (-0.1, 0.5)):
            name = f"{la:+.1f}>{lb:+.1f}"
            keep = hi if idx is None else np.isin(np.arange(run.N), idx) & hi
            xs, sh, k = curve(arm, layer, name, keep)
            if idx is not None:                       # bootstrap: weight prompts by how often they were drawn
                w = np.bincount(idx, minlength=run.N).astype(float)
                rows = [run.get("12", f"text:{name}", None, "", x) if (arm == "text" or x == 0.0) else
                        run.get("12", f"chord:{name}", layer, "all", x) for x in xs]
                sh = np.array([((y[k] > 0) * w[k]).sum() / w[k].sum() for y in rows])
            v[name] = xstar(xs, sh)
        return v["-0.5>+0.1"] - v["-0.1>+0.5"], v

    names = [f"{la:+.1f}>{lb:+.1f}" for la, lb in m["pairs"]]
    for name in names:
        xs, sh, k = curve("text", None, name, hi)
        print(f"pair {name} (n={int(k.sum())} high-return): far share by x = 0, 0.1, ..., 1.0")
        print("  text      " + " ".join(f"{100 * v:4.0f}" for v in sh) + f"   x* {xstar(xs, sh):.2f}")
        for layer in m["layers"]:
            xs, sh, _ = curve("chord", layer, name, hi)
            c = m["curvature"][name][str(layer)]
            print(f"  layer {layer:2d}  " + " ".join(f"{100 * v:4.0f}" for v in sh) + f"   x* {xstar(xs, sh):.2f}   real midpoint off the chord: "
                  f"last token {c['last_token']:.2f}, number tokens {c['number_tokens']:.2f} of the chord's length")
    gt, _ = gap("text", None)
    print(f"\ngap = x*(-0.5>+0.1) - x*(-0.1>+0.5); text reference {gt:+.2f}")
    res = {}
    idx_all = np.arange(run.N)
    for layer in m["layers"]:
        g, v = gap("chord", layer)
        boots = [gap("chord", layer, b)[0] for b in C.pair_bootstrap(run.pair, 200, seed=12)]
        lo, hi_ = C.interval(boots) if np.isfinite(boots).any() else (float("nan"), float("nan"))
        verdict = "present" if g >= 0.5 * gt and lo > 0 else "absent" if (g < 0.15 or lo <= 0 <= hi_) else "undecided"
        res[layer] = {"gap": g, "ci": (lo, hi_), "xstar": v, "verdict": verdict}
        print(f"RULE layer {layer:2d}: gap {g:+.2f} [{lo:+.2f}, {hi_:+.2f}] (x* {v['-0.5>+0.1']:.2f} and {v['-0.1>+0.5']:.2f})  -> size geometry {verdict.upper()}")
    out["exp12"] = {"text_gap": gt, "layers": {str(k): v for k, v in res.items()}}


def exp13(dirs: list[Path], out: dict) -> None:
    import re
    T, items = [], {}
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text())
        items.update({it["uid"]: it for it in meta["items"]})
        T += [dict(r, layer=meta["layer"], seed=meta["decoding"].get("seed")) for r in C.read_jsonl(d / "replies.jsonl")]
    print(f"\n== Experiment 13: thinking on, sampled generation, {len(items)} high-return prompts ({', '.join(d.name for d in dirs)})")
    ls = np.array([it["l"] for it in items.values()])
    print(f"prompts' l: below the boundary {np.sort(ls[ls < 0])[[0, -1]].round(2).tolist()} (n={int((ls < 0).sum())}), above {np.sort(ls[ls > 0])[[0, -1]].round(2).tolist()} (n={int((ls > 0).sum())})")

    def mentions(text, number):
        forms = {number, number.rstrip("0").rstrip(".")} if "." in number else {number}
        return bool(text) and any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d]|\.\d)", text) for f in forms)

    res = {}
    arms = list(dict.fromkeys((r["arm"], r["layer"]) if r["arm"].startswith("patch") else (r["arm"], None) for r in T))
    for arm, layer in arms:
        rows = {r["uid"]: r for r in T if r["arm"] == arm and (layer is None or r["layer"] == layer)}
        n = len(rows)
        ans = sum(r["choice"] is not None for r in rows.values())
        donor = sum(r["choice"] is not None and (r["choice"] == "far") == (items[u]["donors"]["mirror"]["l"] > 0) for u, r in rows.items())
        own = sum(r["choice"] is not None and (r["choice"] == "far") == (items[u]["l"] > 0) for u, r in rows.items())
        text = {u: (r["thinking"] or "") + " " + (r["answer"] or "") for u, r in rows.items()}
        sd = sum(mentions(text[u], items[u]["donors"]["mirror"]["horizon"].split()[0]) for u in rows)
        so = sum(mentions(text[u], items[u]["horizon"].split()[0]) for u in rows)
        res[f"{arm}|{layer}"] = {"n": n, "answered": ans, "follows_donor": donor, "follows_own": own, "states_donor": sd, "states_own": so}
        tag = f"{arm}" + (f" at layer {layer}" if layer is not None else "")
        line = (f"{tag:32s} n={n} answered {ans}; choice as the donor's horizon implies {donor} ({pct(donor / n)}), as its own {own} ({pct(own / n)}); "
                f"reply states the donor's number {sd} ({pct(sd / n)}), its own {so} ({pct(so / n)})")
        if arm == "patch:mirror":
            v = "supports" if donor / n >= 0.75 and sd / n >= 0.75 else "against" if donor / n <= 0.25 else "undecided"
            line += f"  -> RULE: {v.upper()}"
            res[f"{arm}|{layer}"]["verdict"] = v
        print(line)
    out["exp13"] = res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gemma", type=Path, default=C.RESULTS / "gpu_nothink")
    p.add_argument("--templates", type=Path, nargs="*", default=[C.RESULTS / "gpu_prose", C.RESULTS / "gpu_prose_first"])
    p.add_argument("--models", type=Path, nargs="*", default=[C.RESULTS / "gpu_qwen8b", C.RESULTS / "gpu_qwen32b", C.RESULTS / "gpu_qwen32b_L40"])
    args = p.parse_args()
    out: dict = {}
    g = Run(args.gemma)
    g2 = Run(args.gemma, "unsteered:meta_exp89")
    if g2.y0_arm != "unsteered":
        print(f"experiments 8 and 9 are scored against their own process's unsteered readout; it differs in sign from the "
              f"first run's on {int(((g2.y0 > 0) != (g.y0 > 0)).sum())} of {g.N} prompts (largest |difference| {np.abs(g2.y0 - g.y0).max():.3f} logits)")
    if g2.has("8"):
        exp8(g2, out)
    for E in ("9", "9z", "9a"):
        if g2.has(E):
            exp9(g2, out, E)
    if g2.has("12") and any("exp12" in m for m in g2.metas.values()):
        exp12(g2, out)
    think = sorted(C.RESULTS.glob("think60_*"))
    if think:
        exp13(think, out)
    exp3(g, out, "the bank template", by_phrasing=True)
    return_threshold(g, out, (13, 26))
    for d in args.templates:
        if (d / "readout.jsonl").exists():
            r = Run(d)
            exp3(r, out, f"template {d.name.removeprefix('gpu_')}")
            return_threshold(r, out, (16, 24))
            for E in ("9", "9z", "9a"):
                if r.has(E):
                    exp9(r, out, E)
    for d in args.models:
        if (d / "readout.jsonl").exists():
            r = Run(d)
            later = d.name.endswith("_L40")   # a copy of a model's directory with 9a rerun at later layers (round 6)
            with contextlib.redirect_stdout(io.StringIO() if later else sys.stdout):
                exp3(r, out, "the bank template, second model")
            met = out["exp3"][d.name]["precondition_gap"] >= 0.5
            for E in (("9a",) if later else ("9", "9z", "9a")):
                if r.has(E):
                    exp9(r, out, E, scored=met)
    (C.RESULTS / "gpu2_summary.json").write_text(json.dumps(out, indent=1, default=lambda o: None) + "\n")


if __name__ == "__main__":
    main()
