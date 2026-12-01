"""Figures for REPORT.md: natural states in the toy curve's own coordinates, and t-hat against the true duration.

    ~/miniconda3/envs/mp/bin/python figures.py ~/SPAR/results/curve/curve [layer, 16]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analyze as an  # noqa: E402

CMAP = "Blues"            # one hue, light (short) to dark (long)
CURVE_INK = "#4a4a4a"
T_LIMITS = (-1.5, 5.4)    # log10 days: 45 minutes to 700 years

PANELS = [   # title, selection, label field
    ("toy prompt: the horizon (fit regimes)", dict(bank="B0", role="horizon", meta_regime=an.FIT_REGIMES), "log10_days"),
    ("toy prompt: the delays (same words)", dict(bank="B0", role="delay"), "log10_days"),
    ("templated: durations ahead", dict(bank="B1", cls=("prospective", "same_duration"), role="duration"),
     "log10_days"),
    ("templated: ages / time since", dict(bank="B1", role="past_duration"), "log10_days"),
    ("prose (E21, horizon deleted): all durations", dict(bank="B2", role=("option_delay", "prose_duration")),
     "log10_days"),
    ("templated: distances, masses, money", dict(bank="B1", role="magnitude"), "magnitude_log10"),
]


def draw_curve(ax, man, dims=(0, 1)):
    ax.plot(man.curve[:, dims[0]], man.curve[:, dims[1]], color=CURVE_INK, lw=2, zorder=3, label="toy curve")
    ax.scatter(man.z_means[:, dims[0]], man.z_means[:, dims[1]], s=18, color=CURVE_INK, zorder=4,
               edgecolor="white", linewidth=1)


def curve_coordinates(sites, H, L, out: Path):
    man = an.load_bundle(L)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), sharex=True, sharey=True)
    for ax, (title, want, field) in zip(axes.flat, PANELS):
        idx = an.select(sites, **want)
        Z = man.coords(H[idx])
        lab = an.labels(sites, idx, field)
        lims = (lab.min(), lab.max()) if field == "magnitude_log10" else T_LIMITS
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=lab, cmap=CMAP, vmin=lims[0], vmax=lims[1], s=14, alpha=0.85,
                        edgecolor="white", linewidth=0.3, zorder=2)
        draw_curve(ax, man)
        ax.set_title(f"{title} (n={len(idx)})", fontsize=10)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("log10 base units" if field == "magnitude_log10" else "log10 days", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("toy curve PC1")
    for ax in axes[:, 0]:
        ax.set_ylabel("toy curve PC2")
    for ax in axes.flat:
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Qwen3-8B L{L}, thinking off: states at each expression's last token, in the toy horizon curve's "
                 f"PC1-PC2 (grey: toy curve and its per-horizon means)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def t_hat_scatter(sites, H, L, out: Path):
    man = an.load_bundle(L)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharey=True)
    for ax, (title, want, field) in zip(axes.flat, PANELS):
        idx = an.select(sites, **want)
        t_hat = man.project_t(H[idx])
        lab = an.labels(sites, idx, field)
        jitter = np.random.default_rng(0).normal(0, 0.03, len(idx))
        ax.scatter(lab + jitter, t_hat, s=12, alpha=0.6, color="#2b6cb0", edgecolor="white", linewidth=0.3)
        if field == "log10_days":
            ax.plot(T_LIMITS, T_LIMITS, color=CURVE_INK, lw=1, ls="--", label="t-hat = t")
            ax.set_xlim(T_LIMITS)
        ax.axhspan(*man.t_range, color="#f2f2f2", zorder=0)
        ax.set_title(f"{title}\nSpearman {an.spearman(t_hat, lab):+.2f}", fontsize=10)
        ax.set_xlabel("log10 base units" if field == "magnitude_log10" else "true duration, log10 days")
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("position on toy curve (t-hat), log10 days")
    fig.suptitle(f"Qwen3-8B L{L}: projected position on the toy curve vs the duration written (shaded: the curve's "
                 f"range, 10 days to 500 years)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    results = Path(sys.argv[1]).expanduser()
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    sites, arrays = an.load_sites(results)
    H = np.asarray(arrays[L], dtype=np.float64)
    figdir = Path(__file__).resolve().parent / "figures"
    figdir.mkdir(exist_ok=True)
    curve_coordinates(sites, H, L, figdir / f"curve_coords_L{L}.png")
    t_hat_scatter(sites, H, L, figdir / f"t_hat_L{L}.png")
    print(f"wrote {figdir}")


if __name__ == "__main__":
    main()
