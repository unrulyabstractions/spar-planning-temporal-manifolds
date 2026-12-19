"""Curve vs straight line in the thinking-off centroid edit: four checks on existing readouts (CPU only, $0).

The main run (Gemma 4 31B, L20 " years") found replace - fitline = +7.3 points, and the explainer's post-hoc split put
+21 of it within 0.2-0.4 decades of the boundary. These checks ask whether that gap is the line's *shape* or something
cheaper. 9a (Alan's pilot, the run whose pooled gap set the C4 bar, +7.2 [+4.1, +10.6]) is an out-of-sample check on
the pilot data (different prompts, same model), not an independent replication; what is new on 9a is the band split.
The band definitions were fixed on the main run before 9a was scored in this analysis; whether anyone had looked at a
band split on 9a earlier is not known. The main run's band numbers were already seen in the explainer, so on the main
run everything here is exploratory. The 9a L20 and L26 columns use the same pairs, so they are not independent of
each other, and L26 is not the main run's layer.

1. Bands. follows(arm) by distance of the target from the boundary, |effective l| in the explainer's bins, and the
   paired difference replace - fitline per bin (pair bootstrap, as report_card.py). A pair exactly on a bin edge
   (56 per edge in the main run) goes to the upper bin, as report_card.py's margin does; the explainer's bins leave
   those to float rounding, so its line share near the boundary differs by about a point.
2. Boundary sharpness. A logistic fit of P(chooses far) on effective l over every high-return (prompt, target) pair
   (no 0.2 margin, so the transition itself is in the data). Slope b per decade, 10-90% width = 2 ln 9 / b decades.
   Paired statistic: slope(replace) / slope(fitline) per bootstrap draw.
3. Recalibrated line. Is the line only badly parametrised? For each target t, write the line point (one of the 25 the
   run evaluated) that follows best on one half of the pairs, and score it on the other half (2-fold cross-fit by
   pair), repeated over R = 20 random pair splits (seeds 0..19; one split would make every interval conditional on
   that split). Also the in-sample oracle (chosen on all pairs: an upper bound only over the 25 line points the run
   evaluated, not over every reparametrisation of the line; it piles up at the grid edges, so the true best line point
   may lie past the grid). The same is done for replace, so both arms get the same help.
   Cross-fit reporting: the point estimate is the median over the R splits. The interval is the percentile interval of
   the draw-wise median: in each of the B pair-bootstrap draws, take the median over the R splits, then the 2.5/97.5
   percentiles over draws (the bootstrap resamples pairs with each split's chosen points held fixed). The min-max of
   the R per-split point estimates is shown as "splits a to b", so split sensitivity is visible.
4. Round numbers. The targets written as round numerals ("1.00", "2.00", "10.00", "100.00 years": t = 0, 0.3, 1, 2)
   sit furthest off the line (explainer). replace - fitline with those targets left out, and on them alone. On runs
   with a centroid file, each centroid's distance from the least-squares line is printed too.

    python curve_vs_line.py [--out curve_vs_line.md]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "experiments" / "main_experiment"
sys.path.insert(0, str(ME))
import report_card as rc  # noqa: E402

RUNS = {  # name: (run dir, exp, layer, subset scored by that run's report card)
    "main, Gemma 4 31B L20 (t0_eval_s1, 70 pairs)": (ME / "data/hf_main/steering/results/main_20261204", "m1", 20, "all"),
    "9a L20 (Alan, report half, 31 pairs)": (ME / "data/alan/gpu_nothink", "9a", 20, "report"),
    "9a L26 (Alan, report half, 31 pairs)": (ME / "data/alan/gpu_nothink", "9a", 26, "report"),
}
CENTROIDS = {"main, Gemma 4 31B L20 (t0_eval_s1, 70 pairs)": (ME / "data/hf_main/steering/results/main_20261204/centroids_m1.npz", "L20")}
BANDS = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 3.0)]
BAND_ARMS = ("text", "own", "replace", "fitline", "lineto_m", "sub1", "sub2", "sub4", "sub8", "none")
SLOPE_ARMS = ("text", "own", "replace", "fitline", "lineto_m", "sub4", "none")
ROUND_TARGETS = (0.0, 0.3, 1.0, 2.0)
B, SEED, MARGIN = 2000, 0, 0.2
N_SPLITS = 20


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


def repeated_crossfit(S: rc.Scorer, arm: str, ts, n_splits: int = N_SPLITS) -> list[np.ndarray]:
    """Cross-fit readouts [T, N] of `arm` under n_splits random 2-fold pair splits (seeds 0..n_splits-1)."""
    return [recalibrated(S, arm, ts, pair_folds(S.run, seed))[0] for seed in range(n_splits)]


def pair_folds(run: rc.Run, seed: int = SEED) -> np.ndarray:
    ids = sorted(set(run.pair))
    perm = np.random.default_rng(seed).permutation(len(ids))
    fold_of = {g: int(perm[k] % 2) for k, g in enumerate(ids)}
    return np.array([fold_of[g] for g in run.pair])


# ------------------------------------------------------------------------------------------------ 4. geometry

def line_residuals(path: Path, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Targets, each centroid's distance from the least-squares line c(t) = a + b t, and adjacent-centroid spacing."""
    z = np.load(path)
    t, C = z["targets"].astype(float), z[key].astype(float)
    X = np.stack([np.ones_like(t), t], 1)
    coef, *_ = np.linalg.lstsq(X, C, rcond=None)
    resid = np.linalg.norm(C - X @ coef, axis=1)
    return t, resid, np.linalg.norm(np.diff(C, axis=0), axis=1)


# ------------------------------------------------------------------------------------------------ report

def diff_samples(S, ya, yb, ts, mask=None) -> tuple[np.ndarray, int]:
    ha, oka = hits_and_counted(S, ya, ts)
    hb, okb = hits_and_counted(S, yb, ts)
    ok = oka & okb & (True if mask is None else mask)
    return S.share(ha, ok) - S.share(hb, ok), int(ok.sum())


def share_samples(S, y, ts, mask=None) -> tuple[np.ndarray, int]:
    h, ok = hits_and_counted(S, y, ts)
    ok = ok & (True if mask is None else mask)
    return S.share(h, ok), int(ok.sum())


def diff_stat(S, ya, yb, ts, mask=None) -> rc.Stat:
    return rc.Stat.of(*diff_samples(S, ya, yb, ts, mask))


def share_stat(S, y, ts, mask=None) -> rc.Stat:
    return rc.Stat.of(*share_samples(S, y, ts, mask))


def split_text(samples: list[np.ndarray], fmt: str) -> str:
    """Repeated cross-fit summary of per-split [B + 1] samples: median estimate, interval of the draw-wise median over
    splits, and the min-max of the per-split estimates. fmt: "pct" or "pts"."""
    stack = np.stack(samples)                                       # [R, B + 1], column 0 is the point estimate
    st = rc.Stat.of(np.median(stack, axis=0))
    lo, hi = 100 * stack[:, 0].min(), 100 * stack[:, 0].max()
    if fmt == "pct":
        return f"{st.pct()} (splits {lo:.1f} to {hi:.1f})"
    return f"{st.pts()} (splits {lo:+.1f} to {hi:+.1f})"


def report_run(name: str, d: Path, exp: str, layer: int, subset: str) -> list[str]:
    run = rc.Run(d, exp, layer, subset=subset)
    S = rc.Scorer(run, B, SEED, MARGIN)
    ts = run.targets("replace")
    Y = {a: run.Y(a, ts) for a in present(run, BAND_ARMS)}
    out = [f"## {name}", "", f"`{d.relative_to(ROOT)}`, exp {exp}, layer {layer}, subset `{subset}`: "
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

    # 3. recalibrated line. Rows hold one readout array (as run, oracle) or a list of them (one per cross-fit split).
    near = masks[0]
    out += ["", "### 3. Recalibrated line (each target's point chosen to follow best)", "",
            f"Cross-fit rows: median over {N_SPLITS} random pair splits, interval from the draw-wise median over "
            "splits, 'splits a to b' = min to max of the per-split estimates.", "",
            "| arm | all bands | 0.2–0.4 | replace - arm, all | replace - arm, 0.2–0.4 |", "|---|---|---|---|---|"]
    rows = {"fitline (as run)": Y["fitline"], "replace (as run)": Y["replace"]}
    chosen = {}
    for arm in ("fitline", "replace"):
        rows[f"{arm}, cross-fit"] = repeated_crossfit(S, arm, ts)
        rows[f"{arm}, in-sample oracle"], (chosen[arm],) = recalibrated(S, arm, ts, None)

    def cell(kind, ya, yb=None, mask=None):
        """Text for a share (kind 'share') or a difference of two arms; either arm may be a list of split readouts."""
        n_splits = max(len(y) for y in (ya, yb) if isinstance(y, list)) if isinstance(ya, list) or isinstance(yb, list) else 0
        pick = lambda y, r: y[r] if isinstance(y, list) else y
        samples = [(share_samples(S, pick(ya, r), ts, mask) if kind == "share"
                    else diff_samples(S, pick(ya, r), pick(yb, r), ts, mask))[0] for r in range(max(n_splits, 1))]
        if n_splits:
            return split_text(samples, "pct" if kind == "share" else "pts")
        st = rc.Stat.of(samples[0])
        return st.pct() if kind == "share" else st.pts()

    for label, y in rows.items():
        out.append(f"| {label} | {cell('share', y)} | {cell('share', y, mask=near)} | "
                   f"{cell('diff', Y['replace'], y)} | {cell('diff', Y['replace'], y, near)} |")
    out += ["", "Like for like (both arms recalibrated the same way):", "",
            "| comparison | all bands | 0.2–0.4 |", "|---|---|---|"]
    for how in ("cross-fit", "in-sample oracle"):
        ya, yb = rows[f"replace, {how}"], rows[f"fitline, {how}"]
        out.append(f"| replace - fitline, both {how} | {cell('diff', ya, yb)} | {cell('diff', ya, yb, near)} |")
    for arm in ("fitline", "replace"):
        moved = [f"{ts[k]:.1f}→{ts[j]:.1f}" for k, j in enumerate(chosen[arm]) if j != k]
        at_low, at_high = int((chosen[arm] == 0).sum()), int((chosen[arm] >= len(ts) - 2).sum())
        out.append(f"\nIn-sample oracle, {arm}: {len(moved)} of {len(ts)} targets take another point"
                   + (f" ({', '.join(moved)})" if moved else "")
                   + f". Targets whose chosen point is the lowest grid point ({ts[0]:.1f}): {at_low}; one of the "
                   f"highest two ({ts[-2]:.1f}, {ts[-1]:.1f}): {at_high}.")

    # 4. round numbers
    is_round = np.isin(np.round(ts, 4), ROUND_TARGETS)[:, None]
    out += ["", "### 4. Round-numeral targets (t = " + ", ".join(map(str, ROUND_TARGETS)) + ")", "",
            "| targets | replace - fitline, all bands | replace - fitline, 0.2–0.4 | n counted, 0.2–0.4 |", "|---|---|---|---|"]
    for label, m in (("all", None), ("without round", ~is_round), ("round only", is_round)):
        mm = np.ones_like(near) if m is None else np.broadcast_to(m, near.shape)
        d_near = diff_stat(S, Y["replace"], Y["fitline"], ts, near & mm)
        out.append(f"| {label} | {diff_stat(S, Y['replace'], Y['fitline'], ts, mm).pts()} | {d_near.pts()} | {d_near.n} |")
    if name in CENTROIDS:
        t, resid, step = line_residuals(*CENTROIDS[name])
        order = np.argsort(-resid)
        out += ["", f"Centroid distance from the least-squares line (adjacent centroids are {step.min():.0f}–"
                f"{step.max():.0f} apart): largest " + ", ".join(f"t={t[k]:.1f} ({resid[k]:.0f})" for k in order[:6])
                + f"; median {np.median(resid):.0f}."]
    return out + [""]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("curve_vs_line.md"))
    args = p.parse_args(argv)
    lines = ["# Curve vs line: checks on existing readouts", "",
             "Generated by `exploratory/jared/analysis/curve_vs_line.py` (definitions in its docstring). "
             f"95% intervals: {B} "
             "bootstrap draws over prompt pairs. Main run: exploratory (its bands were seen first).", "",
             "- 9a is an out-of-sample check on the pilot data (different prompts, same model), not an independent "
             "replication: the pilot's pooled gap set the C4 bar (+7.2 [+4.1, +10.6]); what is new on 9a is the band "
             "split. The band definitions were fixed on the main run before 9a was scored in this analysis; whether "
             "anyone had looked at a band split on 9a earlier is not known. The 9a L20 and L26 columns use the same "
             "pairs, so they are not independent of each other, and L26 is not the main run's layer.",
             "- Cross-fit rows are repeated cross-fitting: the median over "
             f"{N_SPLITS} random pair splits; 'splits a to b' is the range of the per-split estimates, so it shows how "
             "much the answer depends on the split.",
             "- The in-sample oracle is an upper bound only over the 25 line points the run evaluated (the grid). It "
             "piles up at the grid edges, so the true best line point may lie past the grid.",
             "- Comparing arms: 'replace - arm' in the first table pairs replace as run or helped against the arm "
             "helped by an oracle or cross-fit, which is uneven (replace gets less help). On 9a L26 the "
             "near-boundary 'replace (as run) - fitline oracle' is about zero for that reason; the like-for-like "
             "rows, where both arms get the same help (cross-fit and oracle), stay positive near the boundary.", ""]
    for name, spec in RUNS.items():
        lines += report_run(name, *spec)
    args.out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
