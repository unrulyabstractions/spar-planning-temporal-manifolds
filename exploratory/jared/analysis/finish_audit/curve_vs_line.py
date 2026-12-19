"""Curve vs straight line in the thinking-off centroid edit: four checks on existing readouts (CPU only, $0).

The main run (Gemma 4 31B, L20 " years") found replace - fitline = +7.3 points, and the explainer's post-hoc split put
+21 of it within 0.2-0.4 decades of the boundary. These checks ask whether that gap is the line's *shape* or something
cheaper. The definitions below were fixed before running on Alan's 9a readouts, which serve as the replication
(the main run's band numbers were already seen in the explainer, so on the main run everything here is exploratory).

1. Bands. follows(arm) by distance of the target from the boundary, |effective l| in the explainer's bins, and the
   paired difference replace - fitline per bin (pair bootstrap, as report_card.py). A pair exactly on a bin edge
   (56 per edge in the main run) goes to the upper bin, as report_card.py's margin does; the explainer's bins leave
   those to float rounding, so its line share near the boundary differs by about a point.
2. Boundary sharpness. A logistic fit of P(chooses far) on effective l over every high-return (prompt, target) pair
   (no 0.2 margin, so the transition itself is in the data). Slope b per decade, 10-90% width = 2 ln 9 / b decades.
   Paired statistic: slope(replace) / slope(fitline) per bootstrap draw.
3. Recalibrated line. Is the line only badly parametrised? For each target t, write the line point (one of the 25 the
   run evaluated) that follows best on one half of the pairs, and score it on the other half (2-fold cross-fit by
   pair). Also the in-sample oracle (chosen on all pairs: an upper bound for any reparametrisation of the line).
   The same is done for replace, so both arms get the same help.
4. Round numbers. The targets written as round numerals ("1.00", "2.00", "10.00", "100.00 years": t = 0, 0.3, 1, 2)
   sit furthest off the line (explainer). replace - fitline with those targets left out, and on them alone. On runs
   with a centroid file, each centroid's distance from the least-squares line is printed too.

Copied from commit 6645340 (branch `jared`, jared/analysis/curve_vs_line.py) for the finish audit, where it is run on
the cross-model main-protocol runs (phi-4) next to the Gemma main run. Changes from that commit, all post hoc and
exploratory: the runs come from the command line instead of a fixed table; the band table adds the share of near-ties
(|y| < 1 logit) and replace - fitline with near-ties counted as misses (phi-4's logits are about 4x smaller than
Gemma's); and the geometry line adds the share of centroid variance off the fitted line (steer_horizon.py's
`line_residual_share`). The centroid file is read from RUN/centroids_EXP.npz, key L<layer>, when it exists.

    python curve_vs_line.py RUN:EXP:LAYER:SUBSET [...] > outputs/curve_vs_line_xmodel.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "experiments" / "main_experiment"))
import report_card as rc  # noqa: E402

TIE = 1.0           # report_card.py's near-tie threshold, in logits
BANDS = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 3.0)]
BAND_ARMS = ("text", "own", "replace", "fitline", "lineto_m", "sub1", "sub2", "sub4", "sub8", "none")
SLOPE_ARMS = ("text", "own", "replace", "fitline", "lineto_m", "sub4", "none")
ROUND_TARGETS = (0.0, 0.3, 1.0, 2.0)
B, SEED, MARGIN = 2000, 0, 0.2


# ------------------------------------------------------------------------------------------------ shared helpers

def hits_and_counted(S: rc.Scorer, y: np.ndarray, ts: list[float], margin: float = MARGIN):
    """hit[t, i]: the readout's sign follows the target; ok[t, i]: the pair is counted (high-return, |eff| >= margin)."""
    eff = S.eff(ts)
    ok = (np.abs(eff) >= margin - 1e-9) & S.run.keep[None, :] & np.isfinite(y)
    return (y > 0) == (eff > 0), ok


def band_mask(S: rc.Scorer, ts, lo, hi):
    d = np.abs(S.eff(ts))
    return (d >= lo - 1e-9) & (d < hi - 1e-9)


def present(run: rc.Run, arms) -> list[str]:
    return [a for a in arms if a == "none" or run.arm_key(a)]


# ------------------------------------------------------------------------------------------------ 2. logistic slope

def logistic_fits(x: np.ndarray, far: np.ndarray, W: np.ndarray, iters: int = 30, ridge: float = 1e-3) -> np.ndarray:
    """Weighted logistic regression far ~ a + b x, one fit per row of W [B, n]. Returns b per row [B].
    Newton steps on all rows at once; a small ridge on b keeps a separable draw finite."""
    a = np.zeros(len(W))
    b = np.zeros(len(W))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a[:, None] + b[:, None] * x[None, :])))
        r = W * (far[None, :] - p)                      # weighted residuals
        v = W * p * (1 - p)                             # weighted variances
        g_a, g_b = r.sum(1), (r * x).sum(1) - ridge * b
        h_aa, h_ab, h_bb = v.sum(1), (v * x).sum(1), (v * x * x).sum(1) + ridge
        det = h_aa * h_bb - h_ab ** 2
        a += (h_bb * g_a - h_ab * g_b) / det
        b += (h_aa * g_b - h_ab * g_a) / det
    return b


def slope_samples(S: rc.Scorer, arm: str, ts) -> np.ndarray:
    """[B + 1] slopes of P(far) on effective l over every high-return pair; row 0 is the point estimate."""
    y = S.run.Y(arm, ts)
    eff = S.eff(ts)
    use = S.run.keep[None, :] & np.isfinite(y)
    t_idx, i_idx = np.nonzero(use)
    return logistic_fits(eff[t_idx, i_idx], (y[t_idx, i_idx] > 0).astype(float), S.W[:, i_idx])


# ------------------------------------------------------------------------------------------------ 3. recalibration

def choose_points(S: rc.Scorer, y_points: np.ndarray, ts, items: np.ndarray) -> np.ndarray:
    """For each target, the index of the evaluated point (row of y_points) that follows best on `items`.
    Ties go to the point closest to the target's own, so an arm that needs no help keeps its own points."""
    eff = S.eff(ts)                                                     # [T, N]
    far = y_points > 0                                                  # [J, N]
    ok = (np.abs(eff) >= MARGIN - 1e-9) & S.run.keep[None, :] & items[None, :]
    hit = (far[None, :, :] == (eff[:, None, :] > 0)) & ok[:, None, :] & np.isfinite(y_points)[None, :, :]
    score = hit.sum(2) / np.maximum(ok.sum(1), 1)[:, None]              # [T, J]
    T = len(ts)
    distance = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    return np.argmax(score - 1e-6 * distance, axis=1)


def recalibrated(S: rc.Scorer, arm: str, ts, folds: np.ndarray | None) -> tuple[np.ndarray, list[np.ndarray]]:
    """Readouts [T, N] of `arm` with each target's point chosen on the other fold (folds: fold id per item), or on all
    items (folds None: the in-sample oracle). Also returns the chosen indices per fold."""
    y_points = S.run.Y(arm, ts)
    if folds is None:
        j = choose_points(S, y_points, ts, np.ones(S.run.N, bool))
        return y_points[j], [j]
    out = np.full_like(y_points, np.nan)
    chosen = []
    for f in np.unique(folds):
        j = choose_points(S, y_points, ts, folds != f)
        out[:, folds == f] = y_points[j][:, folds == f]
        chosen.append(j)
    return out, chosen


def pair_folds(run: rc.Run, seed: int = SEED) -> np.ndarray:
    ids = sorted(set(run.pair))
    perm = np.random.default_rng(seed).permutation(len(ids))
    fold_of = {g: int(perm[k] % 2) for k, g in enumerate(ids)}
    return np.array([fold_of[g] for g in run.pair])


# ------------------------------------------------------------------------------------------------ 4. geometry

def line_residuals(path: Path, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Targets, each centroid's distance from the least-squares line c(t) = a + b t, adjacent-centroid spacing, and
    the share of centroid variance off that line."""
    z = np.load(path)
    t, C = z["targets"].astype(float), z[key].astype(float)
    X = np.stack([np.ones_like(t), t], 1)
    coef, *_ = np.linalg.lstsq(X, C, rcond=None)
    resid = np.linalg.norm(C - X @ coef, axis=1)
    off_line_share = float((resid ** 2).sum() / ((C - C.mean(0)) ** 2).sum())
    return t, resid, np.linalg.norm(np.diff(C, axis=0), axis=1), off_line_share


# ------------------------------------------------------------------------------------------------ report

def diff_stat(S, ya, yb, ts, mask=None, tie: float = 0.0) -> rc.Stat:
    """Paired difference of follows; tie > 0 counts a near-tie (|y| < tie) as a miss, on the same counted pairs."""
    ha, oka = hits_and_counted(S, ya, ts)
    hb, okb = hits_and_counted(S, yb, ts)
    ha, hb = ha & (np.abs(ya) >= tie), hb & (np.abs(yb) >= tie)
    ok = oka & okb & (True if mask is None else mask)
    return rc.Stat.of(S.share(ha, ok) - S.share(hb, ok), int(ok.sum()))


def near_tie_share(S, y, ts, mask) -> rc.Stat:
    _, ok = hits_and_counted(S, y, ts)
    ok = ok & mask
    return rc.Stat.of(S.share(np.abs(y) < TIE, ok), int(ok.sum()))


def share_stat(S, y, ts, mask=None) -> rc.Stat:
    h, ok = hits_and_counted(S, y, ts)
    ok = ok & (True if mask is None else mask)
    return rc.Stat.of(S.share(h, ok), int(ok.sum()))


def report_run(d: Path, exp: str, layer: int, subset: str) -> list[str]:
    run = rc.Run(d, exp, layer, subset=subset)
    S = rc.Scorer(run, B, SEED, MARGIN)
    ts = run.targets("replace")
    Y = {a: run.Y(a, ts) for a in present(run, BAND_ARMS)}
    out = [f"## {d}", "", f"exp {exp}, layer {layer}, subset `{subset}`: "
           f"{int(run.keep.sum())} high-return prompts, {len(ts)} targets.", ""]

    # 1. bands
    out += ["### 1. Follows by distance from the boundary", "",
            "| arm | " + " | ".join(f"{lo}–{hi}" if hi < 3 else f">= {lo}" for lo, hi in BANDS) + " |",
            "|---|" + "---|" * len(BANDS)]
    masks = [band_mask(S, ts, lo, hi) for lo, hi in BANDS]
    for arm, y in Y.items():
        out.append(f"| {arm} | " + " | ".join(share_stat(S, y, ts, m).pct() for m in masks) + " |")
    for other in ("fitline", "lineto_m", "sub4"):
        if other in Y:
            out.append(f"| **replace - {other}** | "
                       + " | ".join(diff_stat(S, Y["replace"], Y[other], ts, m).pts() for m in masks) + " |")
    out.append("| n counted (replace) | " + " | ".join(str(share_stat(S, Y["replace"], ts, m).n) for m in masks) + " |")
    for arm in ("replace", "fitline"):
        out.append(f"| near-tie share (\\|y\\| < {TIE:g}), {arm} | "
                   + " | ".join(near_tie_share(S, Y[arm], ts, m).pct() for m in masks) + " |")
    out.append("| **replace - fitline, near-ties as misses** | "
               + " | ".join(diff_stat(S, Y["replace"], Y["fitline"], ts, m, tie=TIE).pts() for m in masks) + " |")

    # 2. slopes
    out += ["", "### 2. Boundary sharpness (logistic slope of P(far) on effective l, all high-return pairs)", "",
            "| arm | slope per decade | 10–90% width (decades) |", "|---|---|---|"]
    slopes = {a: slope_samples(S, a, ts) for a in present(run, SLOPE_ARMS) if a != "none"}
    for arm, s in slopes.items():
        st = rc.Stat.of(s)
        width = 2 * np.log(9) / s
        out.append(f"| {arm} | {st.num('.2f')} | {rc.Stat.of(width).num('.2f')} |")
    for other in ("fitline", "lineto_m", "sub4"):
        if other in slopes:
            out.append(f"| **slope ratio replace / {other}** | {rc.Stat.of(slopes['replace'] / slopes[other]).num('.2f')} | |")

    # 3. recalibrated line
    folds = pair_folds(run)
    near = masks[0]
    out += ["", "### 3. Recalibrated line (each target's point chosen to follow best)", "",
            "| arm | all bands | 0.2–0.4 | replace - arm, all | replace - arm, 0.2–0.4 |", "|---|---|---|---|---|"]
    rows = {"fitline (as run)": Y["fitline"], "replace (as run)": Y["replace"]}
    chosen = {}
    for arm in ("fitline", "replace"):
        rows[f"{arm}, cross-fit"], _ = recalibrated(S, arm, ts, folds)
        rows[f"{arm}, in-sample oracle"], (chosen[arm],) = recalibrated(S, arm, ts, None)
    for label, y in rows.items():
        out.append(f"| {label} | {share_stat(S, y, ts).pct()} | {share_stat(S, y, ts, near).pct()} | "
                   f"{diff_stat(S, Y['replace'], y, ts).pts()} | {diff_stat(S, Y['replace'], y, ts, near).pts()} |")
    out += ["", "Like for like (both arms recalibrated the same way):", "",
            "| comparison | all bands | 0.2–0.4 |", "|---|---|---|"]
    for how in ("cross-fit", "in-sample oracle"):
        ya, yb = rows[f"replace, {how}"], rows[f"fitline, {how}"]
        out.append(f"| replace - fitline, both {how} | {diff_stat(S, ya, yb, ts).pts()} | "
                   f"{diff_stat(S, ya, yb, ts, near).pts()} |")
    for arm in ("fitline", "replace"):
        moved = [f"{ts[k]:.1f}→{ts[j]:.1f}" for k, j in enumerate(chosen[arm]) if j != k]
        out.append(f"\nIn-sample oracle, {arm}: {len(moved)} of {len(ts)} targets take another point"
                   + (f" ({', '.join(moved)})." if moved else "."))

    # 4. round numbers
    is_round = np.isin(np.round(ts, 4), ROUND_TARGETS)[:, None]
    out += ["", "### 4. Round-numeral targets (t = " + ", ".join(map(str, ROUND_TARGETS)) + ")", "",
            "| targets | replace - fitline, all bands | replace - fitline, 0.2–0.4 | n counted, 0.2–0.4 |", "|---|---|---|---|"]
    for label, m in (("all", None), ("without round", ~is_round), ("round only", is_round)):
        mm = np.ones_like(near) if m is None else np.broadcast_to(m, near.shape)
        d_near = diff_stat(S, Y["replace"], Y["fitline"], ts, near & mm)
        out.append(f"| {label} | {diff_stat(S, Y['replace'], Y['fitline'], ts, mm).pts()} | {d_near.pts()} | {d_near.n} |")
    centroid_file = Path(d) / f"centroids_{exp}.npz"
    if centroid_file.exists():
        t, resid, step, off_line_share = line_residuals(centroid_file, f"L{layer}")
        order = np.argsort(-resid)
        out += ["", f"Centroid distance from the least-squares line (adjacent centroids are {step.min():.0f}–"
                f"{step.max():.0f} apart): largest " + ", ".join(f"t={t[k]:.1f} ({resid[k]:.0f})" for k in order[:6])
                + f"; median {np.median(resid):.0f}. Share of centroid variance off the line: {off_line_share:.3f}."]
    return out + [""]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", help="RUN_DIR:EXP:LAYER:SUBSET")
    args = p.parse_args(argv)
    lines = ["# Curve vs line: checks on existing readouts", "",
             "Generated by `exploratory/jared/analysis/finish_audit/curve_vs_line.py` (definitions in its docstring). "
             "95% "
             f"intervals: {B} bootstrap draws over prompt pairs. Exploratory, post hoc on every run.", ""]
    for spec in args.runs:
        d, exp, layer, subset = spec.split(":")
        lines += report_run(Path(d), exp, int(layer), subset)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
