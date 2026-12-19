"""Curve vs line for the relative shift arms: does a small step along the curve move the choice more than the same
step along the least-squares line? Exploratory (post hoc on every run).

steering/steer_horizon.py writes two arms per shift dl in (+-0.1, +-0.2, +-0.3) decades, both added at the last horizon
token of each prompt (x = dl in readout.jsonl):
    curve   c.shift(own, dl)            = c.at(own + dl) - c.at(own), the step along the centroid curve
    line    c.line_step(own + dl, own)  = (own + dl - own) * slope, the same change of horizon along the fitted line
with own = the prompt's horizon (log10 years), own + dl clamped to the targets' range. No existing scorer of these arms
was found in the repo (main_experiment/, jared/, evaluation/, steering/ on HEAD, jared and origin/main), so the
scoring below is new. Every test prompt sits within 0.5 decades of its boundary (|l| < 0.5), so a shift of 0.1-0.3
often carries the prompt across it.

Per high-return prompt i and shift dl, with l' = l_i + (the clamped step) the effective horizon after the shift:
    moves     sign(y - y_unedited) = sign(dl): the far-minus-near logit moves the way the shift asks
    toward    (y - y_unedited) * sign(dl), in logits
    follows   sign(y) = sign(l'), counted where |l'| >= 0.2 (report_card.py's margin)
    crossing  follows, on the counted pairs where the shift puts the prompt on the other side (sign(l') != sign(l))
    cross_any crossing without the margin (every pair the shift carries across the boundary, l' != 0)
Pairs whose clamped step is 0 are left out. The unedited readout's share on the same pairs is printed for the sign
metrics (on crossing pairs it is the share already on the new side). Bands: |l'| in decades. 95% intervals: 2000 bootstrap draws over prompt
pairs (seed 0), the two arms resampled together. Also printed: the mean edit norm of each arm (the run's meta), since
the curve's step is several times longer than the line's at the same dl, so a curve - line gap here mixes shape and
size.

    python shift_arms.py RUN_DIR:EXP:LAYER [...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "experiments" / "main_experiment"))
from report_card import Run, Scorer, Stat  # noqa: E402

MARGIN = 0.2
BANDS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.0)]


def shifted_l(run: Run, dls: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """[D, N] effective horizon after each shift, and the clamped step itself (the arms clamp own + dl)."""
    ts = run.targets("replace")
    own = np.clip(run.l + run.dlog, ts[0], ts[-1])
    step = np.clip(own[None, :] + np.array(dls)[:, None], ts[0], ts[-1]) - own[None, :]
    return run.l[None, :] + step, step


def outcomes(run: Run, arm: str, dls: list[float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """metric -> (hit or value [D, N], counted [D, N]) for one arm."""
    y = run.Y(arm, dls)
    y0 = run.Y("none", dls)
    l_new, step = shifted_l(run, dls)
    sign_dl = np.sign(np.array(dls))[:, None]
    base = run.keep[None, :] & np.isfinite(y) & np.isfinite(y0) & (np.abs(step) > 1e-9)
    counted = base & (np.abs(l_new) >= MARGIN - 1e-9)
    crossing_any = base & (np.sign(l_new) != np.sign(run.l[None, :])) & (np.abs(l_new) > 1e-9)
    crossing = crossing_any & counted
    follows = (y > 0) == (l_new > 0)
    return {"moves": (np.sign(y - y0) == sign_dl, base), "toward": ((y - y0) * sign_dl, base),
            "follows": (follows, counted), "crossing": (follows, crossing), "cross_any": (follows, crossing_any)}


def stat(S: Scorer, metric: str, value: np.ndarray, ok: np.ndarray) -> np.ndarray:
    return S.mean(value, ok) if metric == "toward" else S.share(value, ok)


def fmt(metric: str, v: np.ndarray, diff: bool = False) -> str:
    st = Stat.of(v)
    if metric == "toward":
        return st.num("+.2f")
    return st.pts() if diff else st.pct()


def report(spec: str) -> None:
    d, exp, layer = spec.split(":")
    run = Run(d, exp, int(layer), subset="all")
    S = Scorer(run, B=2000, seed=0, margin=MARGIN)
    dls = run.targets("curve")
    assert dls == run.targets("line"), "curve and line arms must share their shifts"
    meta = json.loads((Path(d) / f"meta_exp{exp}.json").read_text())
    norms = meta.get(f"exp{exp}", {}).get(f"L{layer}", {}).get("mean_edit_norm", {})
    print(f"=== {d} (exp {exp}, layer {layer}; {int(run.keep.sum())} high-return prompts; shifts {dls})")
    if norms:
        print("  mean edit norm, curve / line: " + ", ".join(
            f"{dl:+.1f}: {norms[f'curve:{dl:+.1f}']:.1f} / {norms[f'line:{dl:+.1f}']:.1f}" for dl in dls))
    by_arm = {arm: outcomes(run, arm, dls) for arm in ("curve", "line", "none")}
    print(f"  {'metric':9s} | {'curve':22s} | {'line':22s} | {'curve - line':22s} | {'n':4s} | unedited, same pairs")
    for metric in ("moves", "toward", "follows", "crossing", "cross_any"):
        (vc, okc), (vl, okl) = by_arm["curve"][metric], by_arm["line"][metric]
        ok = okc & okl
        c, l = stat(S, metric, vc, ok), stat(S, metric, vl, ok)
        unedited = fmt(metric, stat(S, metric, by_arm["none"][metric][0], ok)) if metric not in ("moves", "toward") else "-"
        print(f"  {metric:9s} | {fmt(metric, c):22s} | {fmt(metric, l):22s} | {fmt(metric, c - l, True):22s} | "
              f"{int(ok.sum()):4d} | {unedited}")
    l_new, _ = shifted_l(run, dls)
    dist = np.abs(l_new)
    print("  by |l after shift| (decades):")
    for metric in ("moves", "follows", "cross_any"):
        for lo, hi in BANDS:
            band = (dist >= lo - 1e-9) & (dist < hi - 1e-9)
            (vc, okc), (vl, okl) = by_arm["curve"][metric], by_arm["line"][metric]
            ok = okc & okl & band
            if not ok.any():
                continue
            c, l = stat(S, metric, vc, ok), stat(S, metric, vl, ok)
            print(f"    {metric:8s} {lo:.1f}-{hi:.1f} | curve {fmt(metric, c)} | line {fmt(metric, l)} | "
                  f"curve - line {fmt(metric, c - l, True)} | n {int(ok.sum())}")


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        report(spec)
