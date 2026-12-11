"""Shared figure style for the report, poster and talk (spec: STYLE.md next to this file).

    import figstyle as fs
    fs.use()
    fig, ax = plt.subplots(figsize=(fs.MAIN_W, 2.6))
    ...
    fs.save(fig, out_dir / "fig_name")   # writes fig_name.pdf and fig_name.png

Figures are drawn at their printed size, so the font sizes below are real sizes on paper.
"""
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Printed widths (inches).
MAIN_W = 6.5
APPENDIX_W = 5.5

# Type sizes (pt).
BASE_PT = 8.5
TICK_PT = 8.0
SMALL_PT = 7.5

# Colours.
INK = "#0d1117"
SECONDARY = "#3b4450"
GRID = "#d5dae0"
COLOR = {
    "method": "#4a2ac5",  # replace / move-to / leave-one-out
    "line": "#e64b4b",    # fitted straight line (main competitor)
    "text": "#265f0e",    # text rewrite (ceiling)
    "patch": "#8fc45e",   # per-prompt patch
    "probe": "#9a6fb0",   # CAA / probe directions
    "none": "#6e7781",    # no edit
    "null": "#b9c0c8",    # null draws
}
HORIZON_RAMP = ["#24135f", "#4a2ac5", "#2f6fc0", "#00a4ac", "#5cbf6a", "#c9df5a", "#f5ec8a"]
HORIZON_CMAP = mpl.colors.LinearSegmentedColormap.from_list("horizon", HORIZON_RAMP)

# Marks (pt).
LW = 2.2
LW_METHOD = LW * 1.1
LW_CI = 2.5
MS_POINT = 7
MS_LINE = 5
POINT_EDGE = 0.8


def use():
    """Register the vendored fonts and set matplotlib's defaults to the spec."""
    for ttf in sorted(FONT_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(ttf))
    mpl.rcParams.update({
        "font.family": "Inter", "font.monospace": ["JetBrains Mono"], "font.size": BASE_PT,
        # mathtext in the same faces, so \mathtt{...} sets tokens in JetBrains Mono inside an Inter label
        "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold", "mathtext.tt": "JetBrains Mono",
        "mathtext.sf": "Inter", "mathtext.cal": "Inter",  # unused slots; the defaults name fonts that aren't here
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.labelsize": BASE_PT, "axes.labelweight": "bold",
        "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": TICK_PT,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": LW, "lines.markersize": MS_LINE, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.labelcolor": INK,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, keep text selectable
        "savefig.dpi": 300,
    })


def token(text):
    """A model token such as ' years', quoted and set in JetBrains Mono inside a normal label (via mathtext).

    The quotes stay outside the mono run: mathtext has no '"' glyph.
    """
    escaped = text.replace("\\", r"\\").replace(" ", r"\ ").replace("_", r"\_").replace("$", r"\$")
    return rf'"$\mathtt{{{escaped}}}$"'


def point_interval(ax, at, est, lo, hi, color, horizontal=True, marker="o", hollow=False):
    """A 95% interval (round-capped bar) with its point estimate, at category position `at`.

    hollow=True draws a white-filled marker and a dashed bar: the variant of a series that shares its colour
    (the size-matched line next to the fitted line).
    """
    bar = dict(color=color, lw=LW_CI, solid_capstyle="round", dash_capstyle="round", ls=(0, (1.2, 1.6)) if hollow else "-")
    mark = point_marker(color, hollow)
    if horizontal:
        ax.plot([lo, hi], [at, at], **bar)
        ax.plot(est, at, marker, **mark)
    else:
        ax.plot([at, at], [lo, hi], **bar)
        ax.plot(at, est, marker, **mark)


def point_marker(color, hollow=False):
    """Marker style for a point estimate: filled with a thin white edge, or white-filled with a coloured edge."""
    if hollow:
        return dict(ms=MS_POINT, mfc="white", mec=color, mew=1.6, ls="none")
    return dict(color=color, ms=MS_POINT, mec="white", mew=POINT_EDGE, ls="none")


def panel_label(ax, letter):
    """Bold (a), (b), ... at the top left of a panel, outside the plotting area."""
    ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=BASE_PT)


def save(fig, path):
    """Write path.pdf (fonts embedded, for LaTeX) and a 300-dpi path.png, at the figure's own size."""
    path = Path(path)
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix))
