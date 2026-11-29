"""Score experiments 3 to 7 against the rules of PLAN.md. CPU only; reads what gpu_run.py and exp6_thinking_on.py wrote.

    cd steering && .venv/bin/python evidence/analyze_gpu.py [--nothink evidence/results/gpu_nothink] [--think evidence/results/gpu_think]

Prints the tables and writes results/gpu_summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

NAN = float("nan")


def arr(y) -> np.ndarray:
    return np.array([NAN if v is None else v for v in y], float)


def share(mask_true: np.ndarray, keep: np.ndarray) -> tuple[float, int]:
    return (float(mask_true[keep].mean()), int(keep.sum())) if keep.any() else (NAN, 0)


def pct(v: float) -> str:
    return "  n/a" if v != v else f"{100 * v:5.1f}%"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nothink", type=Path, default=C.RESULTS / "gpu_nothink")
    p.add_argument("--think", type=Path, default=C.RESULTS / "gpu_think")
    args = p.parse_args()
    summary: dict = {}

    items = C.read_jsonl(args.nothink / "items.jsonl")
    R = C.read_jsonl(args.nothink / "readout.jsonl")
    meta = json.loads((args.nothink / "meta.json").read_text())
    first = args.nothink / "meta_exp345.json"       # the first process's record: the layer selection of experiment 3
    if first.exists():                              # (a later process re-derives it, and a near-tie can change it)
        m1 = json.loads(first.read_text())
        if m1["exp3"]["selected_layer"] != meta["exp3"]["selected_layer"]:
            print(f"NOTE: the first process selected layer {m1['exp3']['selected_layer']}; the process that ran the later stages "
                  f"re-derived layer {meta['exp3']['selected_layer']} from recomputed unsteered readouts. The first is used.")
        meta = {**meta, "exp3": m1["exp3"], "code_commit_first": m1["code_commit"], "padding_check_max_abs_diff": m1["padding_check_max_abs_diff"]}
    N = len(items)
    l = np.array([it["l"] for it in items])
    rstar = np.array([it["rstar"] for it in items])
    high = rstar >= C.HIGH_RETURN
    sel = np.array([it["selection_half"] for it in items])
    rep = ~sel
    regime = np.array([it["regime"] for it in items])

    def get(exp, arm, layer=None, where="", x=None):
        rows = [r for r in R if r["exp"] == exp and r["arm"] == arm and r["layer"] == layer and r["where"] == where
                and (x is None or abs(r["x"] - x) < 1e-9)]
        if len(rows) != 1:
            raise KeyError(f"{len(rows)} rows for {(exp, arm, layer, where, x)}")
        return arr(rows[0]["y"])

    y0 = get("0", "unsteered")
    dprompt = {name: get("0", f"donor_prompt:{name}") for name in ("mirror", "same", "shiftp", "shiftm")}
    e3 = meta["exp3"]
    Ls, Llate, Lpart = e3["selected_layer"], e3["late_layer"], e3["partial_layer"]
    layers = sorted({r["layer"] for r in R if r["exp"] == "3" and r["arm"] == "mirror" and r["where"] == "all" and r["x"] == 1.0})
    print(f"model {meta['model']['model_id']}, code {meta['code_commit']}; {N} verification prompts, {int(high.sum())} high-return; "
          f"donors: " + ", ".join(f"{k} {int((~np.isnan(v)).sum())}" for k, v in dprompt.items()))
    print(f"padding check (batch of 1 against padded batch): max |difference in y| {meta['padding_check_max_abs_diff']:.3f}")

    # ---- experiment 3
    print("\n== Experiment 3: donor patch at the horizon tokens (thinking off, readout)")
    valid = high & ~np.isnan(dprompt["mirror"]) & ((dprompt["mirror"] > 0) != (y0 > 0))
    has = high & ~np.isnan(dprompt["mirror"])
    print(f"text-level ceiling: of {int(has.sum())} high-return prompts with a mirror donor, the donor prompt itself reads "
          f"the other way on {int(valid.sum())} ({pct(valid.sum() / has.sum())})")

    def flip(y, keep):
        return share((y > 0) == (dprompt["mirror"] > 0), valid & keep)

    print("layer   selection half   report half     all      (share of those prompts whose readout follows the donor)")
    prof = {}
    for layer in layers:
        y = get("3", "mirror", layer, "all", 1.0)
        prof[layer] = {"selection": flip(y, sel), "report": flip(y, rep), "all": flip(y, np.ones(N, bool))}
        mark = " <- selected" if layer == Ls else " <- late edge" if layer == Llate else " <- partial" if layer == Lpart else ""
        print(f"{layer:5d}   {pct(prof[layer]['selection'][0])} (n={prof[layer]['selection'][1]:2d})   "
              f"{pct(prof[layer]['report'][0])} (n={prof[layer]['report'][1]:2d})   {pct(prof[layer]['all'][0])}{mark}")
    grid = sorted({r["layer"] for r in R if r["exp"] == "3" and r["arm"] == "same"})
    print("\nlayer   mirror: all tokens / last token only / number tokens only     same-side: share whose readout sign changes   (report half)")
    same_change = {}
    for layer in grid:
        row = [flip(get("3", "mirror", layer, w, 1.0), rep)[0] for w in ("all", "last", "number")]
        ys = get("3", "same", layer, "all", 1.0)
        keep = high & rep & ~np.isnan(ys)
        same_change[layer] = share((ys > 0) != (y0 > 0), keep)
        print(f"{layer:5d}   {pct(row[0])} / {pct(row[1])} / {pct(row[2])}                              {pct(same_change[layer][0])} (n={same_change[layer][1]})")
    keep = high & rep & ~np.isnan(dprompt["same"])
    same_text = share((dprompt["same"] > 0) != (y0 > 0), keep)
    print(f"for reference, the same-side donor PROMPT itself changes the readout's sign on {pct(same_text[0])} (n={same_text[1]})")
    print("partial patches at the selected layer (x = share of the way to the donor), report half: " +
          ", ".join(f"x={x}: {pct(flip(get('3', 'mirror', Ls, 'all', x), rep)[0])}" for x in (0.25, 0.5, 0.75, 1.0)))
    # Supplementary (added after seeing the data): how much of what the donor PROMPT does to the readout does the
    # patch reproduce? All prompts with that donor, not only those that flip. recovered = sum((y_patch - y0) *
    # (y_donor - y0)) / sum((y_donor - y0)^2): 1 means the patch moves y exactly as rewriting the horizon does.
    def recovered(yp, yd):
        ok = ~np.isnan(yp) & ~np.isnan(yd)
        return float(((yp - y0) * (yd - y0))[ok].sum() / ((yd - y0) ** 2)[ok].sum()), share((yp > 0) == (yd > 0), ok)[0]

    print("\nsupplementary: share of the donor prompt's effect on y that the patch reproduces / share of prompts with the donor prompt's sign (all prompts)")
    print("layer    mirror            same-side         shift+            shift-            mirror, last token   mirror, number tokens")
    rec_table = {}
    for layer in grid:
        cells = [recovered(get("3", "mirror", layer, "all", 1.0), dprompt["mirror"])]
        cells += [recovered(get("3", arm, layer, "all", 1.0), dprompt[arm]) for arm in ("same", "shiftp", "shiftm")]
        cells += [recovered(get("3", "mirror", layer, w, 1.0), dprompt["mirror"]) for w in ("last", "number")]
        rec_table[layer] = cells
        print(f"{layer:5d}   " + "   ".join(f"{a:5.2f} / {pct(b)}" for a, b in cells))
    print("mirror, every layer: " + " ".join(f"{layer}:{recovered(get('3', 'mirror', layer, 'all', 1.0), dprompt['mirror'])[0]:.2f}" for layer in layers))
    summary["exp3_recovered"] = {str(k): v for k, v in rec_table.items()}
    f3, n3 = prof[Ls]["report"]
    s3 = same_change[Ls][0]
    best_any = max(v["all"][0] for v in prof.values())
    verdict3 = "supports" if f3 >= 0.8 and s3 <= 0.10 else "kills the site" if best_any < 0.30 else "partial"
    print(f"RULE: at the selected layer {Ls}, report half: follows the mirror donor {pct(f3)} (n={n3}); same-side changes {pct(s3)}. "
          f"Best layer over all prompts {pct(best_any)}.  -> {verdict3.upper()}")
    summary["exp3"] = {"selected_layer": Ls, "report_half_flip": f3, "n": n3, "same_side_change": s3, "verdict": verdict3,
                       "profile": {str(k): v for k, v in prof.items()}}

    # ---- experiment 4
    G = {(g["arm"], g["layer"]): g["replies"] for g in C.read_jsonl(args.nothink / "generation.jsonl")}
    print("\n== Experiment 4: readout against real generation (thinking off, greedy)")

    def chose_far(replies) -> np.ndarray:
        return np.array([NAN if (r is None or r["choice"] is None) else float(r["choice"] == "far") for r in replies])

    g0 = chose_far(G[("unsteered", None)])
    print("arm                      parsed   agree (all parsed)   agree (|y| >= 1)   far share, high-return: generated / readout")
    agree_rows = {}
    for (arm, layer), replies in G.items():
        if arm[0].isdigit():      # generation checks of later experiments (PLAN2.md), appended to the same file;
            continue              # analyze2.py scores those
        g = chose_far(replies)
        y = y0 if arm == "unsteered" else dprompt["mirror"] if arm == "donor_prompt:mirror" else get("3", arm, layer, "all", 1.0)
        ok = ~np.isnan(g) & ~np.isnan(y)
        strong = ok & (np.abs(y) >= 1)
        a_all, a_strong = share((y > 0) == (g == 1), ok), share((y > 0) == (g == 1), strong)
        fg, fr = share(g == 1, ok & high)[0], share(y > 0, ok & high)[0]
        agree_rows[f"{arm}@{layer}"] = {"agree_all": a_all, "agree_strong": a_strong, "far_generated": fg, "far_readout": fr,
                                        "parsed": int((~np.isnan(g)).sum()), "attempted": int(sum(r is not None for r in replies))}
        print(f"{arm + ('@L' + str(layer) if layer else ''):24s} {int((~np.isnan(g)).sum()):3d}/{sum(r is not None for r in replies):3d}   "
              f"{pct(a_all[0])} (n={a_all[1]:3d})     {pct(a_strong[0])} (n={a_strong[1]:3d})    {pct(fg)} / {pct(fr)}")
    for layer in sorted({k[1] for k in G if k[0] == "mirror"}):
        gm = chose_far(G[("mirror", layer)])
        ym = get("3", "mirror", layer, "all", 1.0)
        okm = valid & ~np.isnan(gm)
        fg_, fr_ = share(gm == (dprompt["mirror"] > 0), okm), share((ym > 0) == (dprompt["mirror"] > 0), okm)
        if layer == Ls:
            follow_gen, follow_read = fg_, fr_
        print(f"mirror at layer {layer}, high-return prompts whose donor prompt reads the other way: follows the donor in generation "
              f"{pct(fg_[0])}, in the readout {pct(fr_[0])} (n={fg_[1]})")
    gd = chose_far(G[("donor_prompt:mirror", None)]) if ("donor_prompt:mirror", None) in G else None
    if gd is not None:
        okd = has & ~np.isnan(gd) & ~np.isnan(g0)
        print(f"text-level ceiling in generation: the mirror donor prompt is answered differently from the recipient on "
              f"{pct(share(gd != g0, okd)[0])} (n={int(okd.sum())})")
    shift_gap = {}
    for layer in sorted({k[1] for k in G if k[0] == "shiftp"}):
        for arm in ("shiftp", "shiftm"):
            g = chose_far(G[(arm, layer)])
            y = get("3", arm, layer, "all", 1.0)
            ok = high & ~np.isnan(g) & ~np.isnan(g0) & ~np.isnan(y)
            dg = share(g == 1, ok)[0] - share(g0 == 1, ok)[0]
            dr = share(y > 0, ok)[0] - share(y0 > 0, ok)[0]
            if layer == Ls:
                shift_gap[arm] = (dg, dr)
            print(f"{arm} at layer {layer}: change in the share choosing far, high-return: generated {100 * dg:+.1f} points, readout {100 * dr:+.1f} points")
    strong_all = [v["agree_strong"][0] for v in agree_rows.values()]
    orig_metric = abs((agree_rows[f"mirror@{Ls}"]["far_generated"] - agree_rows["unsteered@None"]["far_generated"])
                      - (agree_rows[f"mirror@{Ls}"]["far_readout"] - agree_rows["unsteered@None"]["far_readout"]))
    amended_ok = abs(follow_gen[0] - follow_read[0]) <= 0.10 and all(abs(a - b) <= 0.10 for a, b in shift_gap.values())
    verdict4 = "supports" if min(strong_all) >= 0.95 and amended_ok else "against" if min(strong_all) < 0.90 else "partial"
    print(f"RULE: lowest agreement on |y| >= 1 over the arms {pct(min(strong_all))}; amended effect rule "
          f"{'met' if amended_ok else 'not met'}; original effect metric (mirror's far-share effect, readout minus generation) "
          f"{100 * orig_metric:.1f} points.  -> {verdict4.upper()}")
    summary["exp4"] = {"arms": agree_rows, "follow_generation": follow_gen, "follow_readout": follow_read,
                       "shift_effects_generated_vs_readout": shift_gap, "original_metric_points": 100 * orig_metric, "verdict": verdict4}

    # ---- experiment 5
    print("\n== Experiment 5: a known horizon change against a known choice push (thinking off, readout)")
    stay = np.abs(l) >= 0.25 - 1e-9
    groups = {"low-return both, l>=.25": (regime == "both") & (rstar < C.LOW_RETURN) & (l > 0) & stay,
              "near_only, l<=-.25": (regime == "near_only") & (l < 0) & stay,
              "high-return both, l>=.25": (regime == "both") & high & (l > 0) & stay}
    orig_groups = {"low-return both": (regime == "both") & (rstar < C.LOW_RETURN),
                   "near_only, l<=-.2": (regime == "near_only") & (l <= -0.2 + 1e-9),
                   "high-return both": (regime == "both") & high}

    def describe(y):
        ok = ~np.isnan(y)
        out = {"fit_high": C.fit4(l[ok & high], C.sigmoid(y[ok & high])), "fit_all": C.fit4(l[ok], C.sigmoid(y[ok]))}
        out["shares"] = {k: share(y > 0, m & ok)[0] for k, m in groups.items()}
        out["orig_shares"] = {k: share(y > 0, m & ok)[0] for k, m in orig_groups.items()}
        return out

    def line(name, d, base=None):
        fh, fa = d["fit_high"], d["fit_all"]
        s = "  ".join(f"{pct(v)}" for v in d["shares"].values())
        dl = "" if base is None else f"  (switch {fh['loc'] - base['fit_high']['loc']:+.3f})"
        print(f"{name:26s} high-return: switch {fh['loc']:+.3f} plateaus {fh['lo']:.2f}/{fh['hi']:.2f} | all: switch {fa['loc']:+.3f} "
              f"plateaus {fa['lo']:.2f}/{fa['hi']:.2f} | {s}{dl}")

    print("shares, in order: " + "; ".join(f"{k} (n={int(m.sum())})" for k, m in groups.items()))
    base = describe(y0)
    line("unsteered", base)
    arms5 = {}
    for arm in ("shiftp", "shiftm"):
        arms5[f"text:{arm}"] = describe(dprompt[arm])
        line(f"donor prompt {arm} (text)", arms5[f"text:{arm}"], base)
        arms5[f"patch:{arm}"] = describe(get("3", arm, Ls, "all", 1.0))
        line(f"patch {arm} @L{Ls}", arms5[f"patch:{arm}"], base)
        for layer in (13, 20, 26, 28):
            try:
                arms5[f"patch:{arm}@L{layer}"] = describe(get("3", arm, layer, "all", 1.0))
                line(f"patch {arm} @L{layer}", arms5[f"patch:{arm}@L{layer}"], base)
            except KeyError:
                pass
    choice_rows = sorted((r for r in R if r["exp"] == "5"), key=lambda r: (r["layer"], abs(r["x"]), -r["x"]))
    for r in choice_rows:
        key = f"choice@L{r['layer']} x={r['x']:+.2f}"
        arms5[key] = describe(arr(r["y"]))
        line(key, arms5[key], base)

    def max_share_change(d, which="shares"):
        return max(abs(d[which][k] - base[which][k]) for k in d[which])

    sp, sm = arms5["patch:shiftp"], arms5["patch:shiftm"]
    dsp = sp["fit_high"]["loc"] - base["fit_high"]["loc"]
    dsm = sm["fit_high"]["loc"] - base["fit_high"]["loc"]
    shift_ok = dsp <= -0.10 and dsm >= 0.10 and max_share_change(sp) <= 0.10 and max_share_change(sm) <= 0.10
    choice_max = max((max_share_change(v) for k, v in arms5.items() if k.startswith("choice")), default=NAN)
    verdict5 = "supports" if shift_ok and choice_max >= 0.25 else "partial"
    print(f"RULE (amended shares): shift+ moves the switch {dsp:+.3f}, shift- {dsm:+.3f} decades (need <= -0.10 and >= +0.10); "
          f"largest share change under a shift patch {100 * max(max_share_change(sp), max_share_change(sm)):.1f} points (need <= 10); "
          f"largest share change under a choice arm {100 * choice_max:.1f} points (need >= 25).  -> {verdict5.upper()}")
    print(f"      (original shares, which move by construction: largest change under a shift patch "
          f"{100 * max(max_share_change(sp, 'orig_shares'), max_share_change(sm, 'orig_shares')):.1f} points)")
    summary["exp5"] = {"unsteered": base, "arms": arms5, "verdict": verdict5, "shift_switch_change": [dsp, dsm],
                       "choice_max_share_change": choice_max}

    # ---- experiment 7 (pilot)
    rows7 = [r for r in R if r["exp"] == "7"]
    if rows7:
        print("\n== Experiment 7 (pilot): directions added at the horizon tokens (thinking off, readout)")
        print("arm, layer, tokens, |x|:   change of the switch point (high-return fit) for +x / -x;   far share high-return +x / -x;   "
              "largest change of the three shares")
        rec7 = {}
        for r in sorted(rows7, key=lambda r: (r["arm"].startswith("random"), r["layer"], r["arm"], r["where"], abs(r["x"]), -r["x"])):
            if r["x"] < 0:
                continue
            minus = next(q for q in rows7 if (q["arm"], q["layer"], q["where"]) == (r["arm"], r["layer"], r["where"]) and abs(q["x"] + r["x"]) < 1e-9)
            dp, dm = describe(arr(r["y"])), describe(arr(minus["y"]))
            odd = (dm["fit_high"]["loc"] - dp["fit_high"]["loc"]) / 2          # positive: +x acts as a longer horizon
            fs = (share(arr(r["y"]) > 0, high)[0], share(arr(minus["y"]) > 0, high)[0])
            rec7[(r["arm"], r["layer"], r["where"], r["x"])] = {"delta_switch": odd, "far_plus": fs[0], "far_minus": fs[1],
                                                                "share_change": max(max_share_change(dp), max_share_change(dm)),
                                                                "loc_plus": dp["fit_high"]["loc"], "loc_minus": dm["fit_high"]["loc"]}
        for (arm, layer, where, x), v in rec7.items():
            if not arm.startswith("random"):
                print(f"{arm:10s} L{layer:<3d} {where:5s} x={x:<4}  switch {v['loc_plus'] - base['fit_high']['loc']:+.3f} / "
                      f"{v['loc_minus'] - base['fit_high']['loc']:+.3f}   far {pct(v['far_plus'])} / {pct(v['far_minus'])}   "
                      f"shares {100 * v['share_change']:5.1f} pts")
        rnd = [(k, v) for k, v in rec7.items() if k[0].startswith("random")]
        if rnd:
            (_, layer, where, x) = rnd[0][0]
            big = meta["exp7"]["largest_fitted_effect"]
            mine = rec7[(big["arm"], big["layer"], big["where"], big["x"])]
            null = np.array([v["delta_switch"] for _, v in rnd])
            nullf = np.array([v["far_plus"] - v["far_minus"] for _, v in rnd])
            rank = 1 + int((np.abs(null) >= abs(mine["delta_switch"])).sum())
            rankf = 1 + int((np.abs(nullf) >= abs(mine["far_plus"] - mine["far_minus"])).sum())
            print(f"random directions (K={len(rnd)}) at layer {layer}, {where} tokens, x={x}: half-difference of the switch point between "
                  f"-x and +x: mean {null.mean():+.3f}, largest |.| {np.abs(null).max():.3f}; far(+x) - far(-x): largest |.| {100 * np.abs(nullf).max():.1f} points")
            print(f"the fitted arm chosen on the selection half ({big['arm']}): switch half-difference {mine['delta_switch']:+.3f} "
                  f"(rank {rank} of {len(rnd) + 1}), far(+x) - far(-x) {100 * (mine['far_plus'] - mine['far_minus']):+.1f} points (rank {rankf} of {len(rnd) + 1})")
        for k, v in meta.get("exp7", {}).items():
            if k.startswith("pair_diff"):
                print(f"{k}: norm {v['norm']:.2f} against a typical norm of {v['typical_norm']:.1f}; cosine with " +
                      ", ".join(f"{a} {b:+.2f}" for a, b in v["cosine_with"].items()))
        summary["exp7"] = {f"{a}|L{b}|{c}|{d}": v for (a, b, c, d), v in rec7.items()}

    # ---- experiment 6
    summary["exp6"] = {}
    for think_dir in sorted(args.think.parent.glob(args.think.name + "*")):
        if not (think_dir / "replies.jsonl").exists():
            continue
        T = C.read_jsonl(think_dir / "replies.jsonl")
        tmeta = json.loads((think_dir / "meta.json").read_text())
        print(f"\n== Experiment 6: thinking on, generation, patches at layer {tmeta['layer']} ({think_dir.name}; code {tmeta['code_commit'][:7]})")
        its = {it["uid"]: it for it in tmeta["items"]}
        by = {(r["arm"], r["uid"]): r for r in T}

        def mentions(text: str, number: str) -> bool:
            # the model writes "14.0 years" as "14 years" and "9.690" as "9.69": accept the number without trailing zeros
            forms = {number, number.rstrip("0").rstrip(".")} if "." in number else {number}
            return bool(text) and any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d]|\.\d)", text) for f in forms)

        out6 = {}
        for arm in dict.fromkeys(r["arm"] for r in T):
            rows = [by[(arm, u)] for u in its if (arm, u) in by]
            donor_name = "same" if arm == "patch:same" else "mirror"
            follows = states = states_rec = answered = capped = rereads = 0
            for r in rows:
                it = its[r["uid"]]
                donor_far = it["donors"][donor_name]["l"] > 0
                recip_far = it["l"] > 0
                answered += r["choice"] is not None
                capped += bool(r["hit_token_cap"])
                follows += r["choice"] is not None and (r["choice"] == "far") == donor_far
                text = (r["thinking"] or "") + " " + (r["answer"] or "")
                states += mentions(text, it["donors"][donor_name]["horizon"].split()[0])
                states_rec += mentions(text, it["horizon"].split()[0])
                rereads += re.search(r"re-read|reread|check the prompt|prompt again|Wait", r["thinking"] or "") is not None
                r["_recip_far"], r["_donor_far"] = recip_far, donor_far
            correct_for_recipient = sum(r["choice"] is not None and (r["choice"] == "far") == r["_recip_far"] for r in rows)
            out6[arm] = {"n": len(rows), "answered": answered, "hit_cap": capped, "choice_matches_recipient_horizon": correct_for_recipient,
                         f"choice_matches_{donor_name}_donor_horizon": follows, "reply_states_donor_number": states,
                         "reply_states_recipient_number": states_rec, "reasoning_rereads_or_says_wait": rereads}
            print(f"{arm:14s} n={len(rows)} answered {answered} (cap hit {capped}); choice as the recipient's horizon implies: "
                  f"{correct_for_recipient}; as the {donor_name} donor's horizon implies: {follows}; reply states the donor's number: "
                  f"{states}, the recipient's: {states_rec}; reasoning re-reads the prompt or says Wait: {rereads}")
        if "patch:mirror" in out6:
            m = out6["patch:mirror"]
            f, s = m["choice_matches_mirror_donor_horizon"], m["reply_states_donor_number"]
            verdict6 = "supports" if f >= 18 and s >= 18 else "against" if f <= 6 else "partial"
            print(f"RULE: mirror patch at layer {tmeta['layer']}: choice follows the donor on {f} of {m['n']}, the reply states the donor's "
                  f"horizon number in {s} (the recipient's in {m['reply_states_recipient_number']}).  -> {verdict6.upper()}")
            out6["verdict"] = verdict6
        summary["exp6"][think_dir.name] = out6

    (C.RESULTS / "gpu_summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: None if o != o else o) + "\n")


if __name__ == "__main__":
    main()
