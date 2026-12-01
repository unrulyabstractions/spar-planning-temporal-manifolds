"""Figures for REPORT.md (CPU).

    ~/miniconda3/envs/mp/bin/python figures.py ~/SPAR/results/cd/cd
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analyze import load  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
INK = "#3a3a3a"
GRID = "#e6e6e6"
CMAP = plt.get_cmap("Blues")
FAR_ORDER = ["2 years", "5 years", "10 years", "20 years", "30 years", "50 years"]
LOG_DAYS = {"2 years": 2.863, "5 years": 3.261, "10 years": 3.563, "20 years": 3.864, "30 years": 4.040,
            "50 years": 4.262}


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def far_colour(k):
    return CMAP(0.35 + 0.6 * k / (len(FAR_ORDER) - 1))


def switch_figure(bank, results: Path):
    """Mean y against the horizon, one line per far delay: text, and the curve edit at L8 / L16."""
    meta = {r["uid"]: r["meta"] for r in bank}
    B = [json.loads(line) for line in open(results / "B.jsonl")]
    panels = [("text: horizon rewritten", [(r["meta"]["far_delay"], r["meta"]["t_h"], r["y"])
                                          for r in bank if r["kind"] == "h_sweep"])]
    for L in (8, 16, 24):
        panels.append((f"edit: unit token moved along the curve, L{L}",
                       [(meta[b["uid"]]["far_delay"], b["t"], b["y"]) for b in B
                        if b["exp"] == "h_sweep" and b["layer"] == L]))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    for ax, (title, rows) in zip(axes, panels):
        by = defaultdict(lambda: defaultdict(list))
        for far, t, y in rows:
            by[far][round(t, 2)].append(y)
        for k, far in enumerate(FAR_ORDER):
            ts = sorted(by[far])
            ax.plot(ts, [np.mean(by[far][t]) for t in ts], color=far_colour(k), lw=2, label=f"far delay {far}")
            ax.axvline(LOG_DAYS[far], color=far_colour(k), lw=1, ls=":")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("horizon, log10 days (text value or curve position)")
        style(ax)
    axes[0].set_ylabel("logit(far) − logit(near), mean over bases")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Qwen3-8B, thinking off: the choice flips where the horizon passes the far delay (dotted), in text "
                 "and when only the curve coordinates of the horizon token are moved", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "switch.png", dpi=130)
    plt.close(fig)


def patch_figure(analysis: dict):
    """(a) Edits of the horizon unit token from the other pair member; (b) source-free moves along curves, as the
    sweep-implied share; (c) the whole-state patch by layer. All as shares of the text effect (odd, 95 pairs)."""
    arms = analysis["patches"]["arms"]
    implied = analysis["sweep_implied"]
    fig, (ax, ax1, ax2) = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1.4, 1.2, 0.9]})
    names = [("full_last", "whole state"), ("dpc4", "4 delta dirs\n(dpc4)"), ("curve_src", "steering curve's\n4 dims"),
             ("curve_out", "all but the\ncurve's 4 dims")]
    layers = (8, 16, 24)
    width = 0.8 / len(layers)
    for j, L in enumerate(layers):
        x = np.arange(len(names)) + (j - 1) * width
        ax.bar(x, [arms[f"L{L}_{a}"]["fraction_of_text"] for a, _ in names], width * 0.92,
               color=CMAP(0.4 + 0.25 * j), label=f"L{L}")
        rand = [v["fraction_of_text"] for k, v in arms.items() if k.startswith(f"L{L}_rand")]
        ax.plot([len(names) + (j - 1) * width] * len(rand), rand, "o", ms=3, color=CMAP(0.4 + 0.25 * j))
    ax.set_xticks(list(range(len(names) + 1)), [n for _, n in names] + ["20 random\n4-dim bases"], fontsize=8)
    ax.set_ylabel("share of the text effect")
    ax.set_title("(a) unit token: write the other prompt's values", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    curves = [("bundle", "steering\ncurve (k4)"), ("own", "refit\nk4"), ("own8", "PCA\nk8"), ("own16", "PCA\nk16"),
              ("dpc", "curve in\ndpc4")]
    for j, L in enumerate((8, 16)):
        x = np.arange(len(curves)) + (j - 0.5) * 0.4
        ax1.bar(x, [implied.get(f"L{L}_{c}", np.nan) for c, _ in curves], 0.37, color=CMAP(0.4 + 0.25 * j),
                label=f"L{L}")
        rand = [v for k, v in implied.items() if k.startswith(f"L{L}_rand")]
        ax1.plot([len(curves) + (j - 0.5) * 0.4] * len(rand), rand, "o", ms=3, color=CMAP(0.4 + 0.25 * j))
    ax1.set_xticks(list(range(len(curves) + 1)), [n for _, n in curves] + ["20 random\ncurves"], fontsize=8)
    ax1.set_title("(b) unit token: move along a curve, no source", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    prof = {int(k.split("_")[0][1:]): v["fraction_of_text"] for k, v in arms.items() if k.endswith("full_last_profile")}
    Ls = sorted(prof)
    ax2.plot(Ls, [prof[L] for L in Ls], color=CMAP(0.8), lw=2, marker="o", ms=4)
    ax2.set_xlabel("layer (input of)")
    ax2.set_title("(c) whole-state patch of the unit token, by layer", fontsize=10)
    for a_ in (ax, ax1, ax2):
        a_.axhline(0, color=INK, lw=0.8)
        style(a_)
    fig.tight_layout()
    fig.savefig(FIG / "patches.png", dpi=130)
    plt.close(fig)


def heads_figure(results: Path):
    frac = np.load(results / "D_frac.npy")       # [posvariant, L, H]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    lim = float(np.abs(frac).max())
    for ax, v, title in zip(axes, (0, 1), ("head output patched from the horizon to the answer",
                                            "head output patched at the answer position only")):
        im = ax.imshow(frac[v].T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
        ax.set_xlabel("layer")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("head")
    fig.colorbar(im, ax=axes, fraction=0.03, label="share of the text effect")
    fig.savefig(FIG / "heads.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    results = Path(sys.argv[1]).expanduser()
    FIG.mkdir(exist_ok=True)
    bank = load(results)
    analysis = json.loads((results / "analysis.json").read_text())
    switch_figure(bank, results)
    if "patches" in analysis:
        patch_figure(analysis)
    if (results / "D_frac.npy").exists():
        heads_figure(results)
    print("wrote", FIG)


if __name__ == "__main__":
    main()
