"""How many fresh prompts the main run needs, and what it costs. CPU only; pure calculation from Alan's data.

    python sample_size.py data/alan/gpu_nothink --layer 20 [--out reports/sample_size.md]

Sample size: draw n prompt pairs with replacement from Alan's 31 high-return report-half pairs (both option orders kept
together), recompute each statistic, and read off the spread. That assumes a fresh bank behaves like his prompts
(same generator, same grid); it says nothing about bias, only about noise. For each statistic:
  half-width   1.96 x the bootstrap SD: the +- of the 95% interval with n pairs
  P(lo > bar)  chance the interval's lower end clears the bar if the true value equals today's estimate,
               Phi((estimate - bar) / SD - 1.96)

Cost: forward passes per prompt from the draft design (README.md), at the throughput Alan's logs show for Gemma 4 31B
bf16 thinking off on one H100 (about 42 prompt passes a second at batch 50: run14 45396 passes in 1072 s, run15 101596
in 2360 s, run89 12996 in 310 s), at $1.735 an hour (the H100 he rented).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

import report_card as rc

PASSES_PER_S = 42.0
DOLLARS_PER_H = 1.735


def weights_n(pair_ids, pool, n_draw: int, B: int, seed: int) -> np.ndarray:
    """[B, N] weights for B resamples of n_draw pairs drawn with replacement from the pairs in `pool` (a prompt mask).
    The pool is the whole half (high-, mid- and low-return), so the low-return push check is resampled too."""
    ids = sorted({pair_ids[i] for i in np.flatnonzero(pool)})
    col = {g: k for k, g in enumerate(ids)}
    member = np.array([col.get(g, -1) if pool[i] else -1 for i, g in enumerate(pair_ids)])
    rng = np.random.default_rng(seed)
    counts = np.zeros((B, len(ids)))
    draws = rng.integers(0, len(ids), size=(B, n_draw))
    np.add.at(counts, (np.repeat(np.arange(B), n_draw), draws.ravel()), 1)
    return np.where(member[None, :] >= 0, counts[:, np.maximum(member, 0)], 0.0)


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def stats(run: rc.Run, S: rc.Scorer) -> dict:
    """Name -> per-draw values (S.W rows). Shares and differences in points of 'follows'."""
    ts = rc.common(run, "replace", "moveto", "own", "lineto_m", "fitline")
    f = {a: S.follows(a, ts) for a in ("replace", "moveto", "own", "lineto_m", "fitline", "none", "text")}
    low = run.half & (run.rstar < rc.LOW_RETURN)

    def far_low(a):
        y = run.Y(a, ts)
        ok = S.counted(ts, low, y) & (S.eff(ts) > 0)
        return S.share(y > 0, ok)

    return {
        "moveto - size-matched line (H2, curve vs line)": f["moveto"] - f["lineto_m"],
        "replace - fitted line (H2, replacement form)": f["replace"] - f["fitline"],
        "replace - per-prompt patch (non-inferiority)": f["replace"] - f["own"],
        "replace - no edit (does it steer at all)": f["replace"] - f["none"],
        "replace follows share": f["replace"],
        "low-return far share, replace - text (push check)": far_low("replace") - far_low("text"),
    }


# how each statistic is judged: ("lo", bars) = chance the lower end clears each bar; ("hi", bars) = chance the upper
# end stays below each bar (the push check: low-return far share must not rise much above the text rewrite's)
JUDGE = {
    "replace - per-prompt patch (non-inferiority)": ("lo", [-0.05, -0.03, -0.02, 0.0]),
    "low-return far share, replace - text (push check)": ("hi", [0.05, 0.10, 0.15, 0.20]),
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--exp", default="9a")
    p.add_argument("--layer", type=int, default=20)
    p.add_argument("--n-pairs", type=int, nargs="+", default=[31, 60, 100, 150, 250])
    p.add_argument("--bars", type=float, nargs="+", default=[0.0, 0.02, 0.03, 0.05])
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    run = rc.Run(a.run, a.exp, a.layer)
    S = rc.Scorer(run, 1, 0, 0.2)
    point = {k: float(v[0]) for k, v in stats(run, S).items()}
    all_pairs = {q["pair_id"] for q in run.items}
    high_pairs = {q["pair_id"] for q in run.items if q["rstar"] >= rc.HIGH_RETURN}
    frac_high = len(high_pairs) / len(all_pairs)
    low_pairs_per_half = len({run.pair[i] for i in np.flatnonzero(run.half & (run.rstar < rc.LOW_RETURN))})

    L = [f"# Sample size and cost for the main run (from {run.dir.name}, experiment {a.exp}, layer {a.layer})", "",
         f"Today: {len(high_pairs & {run.pair[i] for i in np.flatnonzero(run.half)})} high-return report-half pairs; "
         f"{len(high_pairs)} of {len(all_pairs)} pairs in Alan's bank are high-return (r* >= {rc.HIGH_RETURN}), so a fresh "
         f"bank of P pairs gives about {frac_high:.2f} P high-return pairs; low-return pairs (r* < {rc.LOW_RETURN}) in "
         f"one half: {low_pairs_per_half}. Draws: {a.B} per n. Values in points of 'follows' unless noted.", ""]
    half_pairs = {run.pair[i] for i in np.flatnonzero(run.half)}
    high_half = {run.pair[i] for i in np.flatnonzero(run.keep)}
    per_high = len(half_pairs) / len(high_half)          # pairs drawn per high-return pair scored
    curves = {}
    for n in a.n_pairs:
        S.W = weights_n(run.pair, run.half, round(n * per_high), a.B, seed=n)
        curves[n] = stats(run, S)
    for name, est in point.items():
        side, bars = JUDGE.get(name, ("lo", a.bars))
        head = " | ".join(f"P(lo > {100 * b:g})" if side == "lo" else f"P(hi < {100 * b:g})" for b in bars)
        L += [f"## {name}", "", f"Estimate today: {100 * est:+.1f}", "",
              f"| high-return pairs scored | prompts to generate | half-width | {head} |",
              "|---|---|---|" + "---|" * len(bars)]
        for n in a.n_pairs:
            sd = float(np.nanstd(curves[n][name]))
            if side == "lo":
                probs = [phi((est - b) / sd - 1.96) if sd > 0 else float(est > b) for b in bars]
            else:
                probs = [phi((b - est) / sd - 1.96) if sd > 0 else float(est < b) for b in bars]
            L.append(f"| {n} | {2 * math.ceil(n / frac_high)} | +-{100 * 1.96 * sd:.1f} | " +
                     " | ".join(f"{100 * q:.0f}%" for q in probs) + " |")
        L.append("")

    # cost: passes per prompt, per design option
    T = 25
    designs = {
        "A. headline arms only (replace, moveto, own, text, line, fitted line; no nulls)": 6 * T,
        "B. A + K = 19 random + 19 shuffled curves": (6 + 38) * T,
        "C. A + K = 99 random + 99 shuffled curves": (6 + 198) * T,
        "D. B + all-token donor patch at 10 layers (positive-control profile)": (6 + 38) * T + 10,
    }
    L += ["## Cost (thinking off, one H100)", "",
          f"Passes per prompt with {T} targets; {PASSES_PER_S:.0f} passes/s; ${DOLLARS_PER_H}/h; plus about 0.5 h per "
          "launch for weights download and load (Alan's setup logs), not included below.", "",
          "| design | passes per prompt | 200 prompts | 400 prompts | 600 prompts |", "|---|---|---|---|---|"]
    for name, per in designs.items():
        cells = []
        for n in (200, 400, 600):
            h = per * n / PASSES_PER_S / 3600
            cells.append(f"{h:.1f} h, ${h * DOLLARS_PER_H:.1f}")
        L.append(f"| {name} | {per} | " + " | ".join(cells) + " |")
    L += ["", "Readout passes only; the centroids (25 targets x ~100 fitting prompts, one capture each) add ~2,500 passes "
          "(~1 min). Thinking-on confirmation is generation, not a readout: Alan's 60-prompt runs took about 1-2 h each.", ""]
    md = "\n".join(L)
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md)


if __name__ == "__main__":
    main()
