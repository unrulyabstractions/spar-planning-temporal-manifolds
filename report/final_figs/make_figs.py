"""Publication figures for the SPAR final report and poster (house style: figstyle/STYLE.md).

Every number comes from report cards and readouts; nothing is typed in. Cards copied from their branches live in
data/ (sources in data/README_sources below). Run:

    python make_figs.py [--phi4-card PATH] [--only transfer,bands,slope,phrase,second_model]

Writes figs/<name>.{pdf,png} and figs/numbers.json (every plotted number).

transfer, phrase and second_model build from the cards in data/. bands and slope rescore raw readouts, which are not
in git; download them once into experiments/main_experiment/data/ (gitignored), from the repo root:

    python -c "from huggingface_hub import snapshot_download as s; s('CodeReclaimers/spar-steering-gemma-4-31b', \
        repo_type='dataset', allow_patterns=['steering/results/main_20261204/*'], local_dir='experiments/main_experiment/data/hf_main')"
    python -c "from huggingface_hub import snapshot_download as s; s('JaredE-D/spar-bridge-plato', \
        repo_type='dataset', allow_patterns=['jared_transfer_phi4/*'], local_dir='experiments/main_experiment/data/hf_jared')"

or point SPAR_MAIN_RUN and SPAR_EVALS at copies elsewhere.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ME = HERE.parents[1] / "experiments" / "main_experiment"
DATA = HERE / "data"
OUT = HERE / "figs"

sys.path.insert(0, str(HERE.parent))  # report/, which holds figstyle/
import figstyle as fs  # noqa: E402

sys.path.insert(0, str(ME))
import report_card as rc  # noqa: E402

# raw readouts for bands and slope (download commands in the docstring)
MAIN_RUN = Path(os.environ.get("SPAR_MAIN_RUN", ME / "data/hf_main/steering/results/main_20261204"))
EVALS = Path(os.environ.get("SPAR_EVALS", ME / "data/hf_jared/jared_transfer_phi4/evaltype_unitfix"))
PHRASE = DATA / "phrase_analysis.json"
PHI4_CARD = DATA / "phi4_m1_L12.json"  # full main protocol, crossmodel-main-run 609f6e5

# bank key -> (label, run directory, card json, null families compared with replace, high-return prompts)
BANKS = {
    "main": ("Main run", MAIN_RUN, DATA / "main_20261204.json"),
    "city": ("City planning", EVALS / "city_values_unitfix", DATA / "evaltype_city_values.json"),
    "fund": ("Fund manager", EVALS / "role_fund_manager", DATA / "evaltype_role_fund_manager.json"),
    "health": ("Public health", EVALS / "public_health_unitfix", DATA / "evaltype_public_health.json"),
}
# the null families that sit next to replace: same form and size as the replace edit
REPLACE_NULLS = ("replace vs random (replace-sized)", "replace vs shuffled curve (replace form)")
BANDS = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 3.0)]
BAND_LABELS = ["0.2–0.4", "0.4–0.6", "0.6–0.9", "0.9–1.3", "≥ 1.3"]
B, SEED, MARGIN = 2000, 0, 0.2


def card(key):
    return json.loads(BANKS[key][2].read_text())


def interval(d):
    """A card entry {'est','lo','hi'} as a tuple in percent (follows) or the raw unit."""
    return d["est"], d["lo"], d["hi"]


# ------------------------------------------------------------------------------------------------ 1. transfer

def transfer_data():
    out = {}
    for key, (label, _, _) in BANKS.items():
        c = card(key)
        nulls = [c["nulls"][k]["null_max"] for k in REPLACE_NULLS if k in c["nulls"]]
        out[key] = {
            "label": label,
            "none": interval(c["arms"]["none"]["follows"]),
            "replace": interval(c["arms"]["replace"]["follows"]),
            "text": interval(c["arms"]["text"]["follows"]),
            "replace_minus_text": interval(c["diffs"]["replace - text"]["follows"]),
            "largest_null": max(nulls),
            "n_pairs": c["n_pairs"],
        }
    return out


def fig_transfer(data):
    fs.use()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(fs.MAIN_W, 2.7), gridspec_kw={"width_ratios": [2.3, 1]})
    arms = [("none", "No edit", fs.COLOR["none"]), ("replace", "Replace", fs.COLOR["method"]),
            ("text", "Text rewrite", fs.COLOR["text"])]
    width = 0.26
    for i, (key, d) in enumerate(data.items()):
        for j, (arm, _, color) in enumerate(arms):
            at = i + (j - 1) * width
            est, lo, hi = d[arm]
            ax.bar(at, 100 * est, width * 0.9, color=color, alpha=0.28, lw=0)
            fs.point_interval(ax, at, 100 * est, 100 * lo, 100 * hi, color, horizontal=False)
        at = i
        ax.plot([at - width * 0.45, at + width * 0.45], [100 * d["largest_null"]] * 2, color=fs.INK, lw=1.6,
                solid_capstyle="butt", zorder=5)
    ax.axhline(50, color=fs.SECONDARY, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xticks(range(len(data)), [d["label"] for d in data.values()])
    ax.set_ylim(40, 101)
    ax.set_ylabel("Answers following the target (%)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.5, lw=0) for _, _, c in arms]
    handles.append(plt.Line2D([0], [0], color=fs.INK, lw=1.6))
    ax.legend(handles, [n for _, n, _ in arms] + ["Largest null draw"], loc="upper center", ncol=4,
              bbox_to_anchor=(0.5, 1.2), handlelength=1.2, columnspacing=1.0, fontsize=fs.SMALL_PT)
    fs.panel_label(ax, "a")
    ax.title.set_position((-0.02, 1.0))

    for i, d in enumerate(data.values()):
        est, lo, hi = d["replace_minus_text"]
        fs.point_interval(ax2, i, 100 * est, 100 * lo, 100 * hi, fs.COLOR["method"], horizontal=False)
    ax2.axhline(0, color=fs.INK, lw=0.8)
    ax2.set_xticks(range(len(data)), ["Main", "City", "Fund", "Health"], fontsize=fs.SMALL_PT)
    ax2.set_xlim(-0.6, len(data) - 0.4)
    ax2.set_ylabel("Replace − text (points)")
    ax2.grid(axis="x", visible=False)
    fs.panel_label(ax2, "b")
    return fig


# ------------------------------------------------------------------------------------------------ 2. bands, slope

def load_scored(key):
    run_dir = BANKS[key][1]
    if not run_dir.is_dir():
        raise FileNotFoundError(f"raw readouts not found at {run_dir}: download them as the make_figs.py docstring says")
    run = rc.Run(run_dir, "m1", 20, subset="all")
    return run, rc.Scorer(run, B=B, seed=SEED, margin=MARGIN)


def bands_data(keys=("main", "city", "fund", "health")):
    """replace - fitline per distance band, as jared/analysis/finish_audit/bands_transfer.py (same bands, margin,
    seed, B; a pair on a band edge goes to the upper band)."""
    out = {}
    for key in keys:
        run, sc = load_scored(key)
        ts = sorted(set(run.targets("replace")) & set(run.targets("fitline")) & set(run.targets("text")))
        dist = np.abs(sc.eff(ts))
        rows = []
        for lo, hi in BANDS:
            in_band = (dist >= lo - 1e-9) & (dist < hi - 1e-9)
            diff = sc.follows("replace", ts, extra=in_band) - sc.follows("fitline", ts, extra=in_band)
            n = int(sc.counted(ts, None, run.Y("replace", ts))[in_band].sum())
            stat = rc.Stat.of(diff)
            rows.append({"band": f"{lo}-{hi}", "est": stat.est, "lo": stat.lo, "hi": stat.hi, "n": n})
        out[key] = {"label": BANKS[key][0], "rows": rows}
    return out


def fig_curve_line_bands(data):
    fs.use()
    fig, axes = plt.subplots(1, 4, figsize=(fs.MAIN_W, 2.5), sharey=True)
    for k, (ax, (key, d)) in enumerate(zip(axes, data.items())):
        color = fs.COLOR["null"] if key == "health" else fs.COLOR["method"]
        for i, r in enumerate(d["rows"]):
            fs.point_interval(ax, i, 100 * r["est"], 100 * r["lo"], 100 * r["hi"], color, horizontal=False)
        ax.axhline(0, color=fs.INK, lw=0.8)
        ax.set_xticks(range(len(BANDS)), BAND_LABELS, rotation=45, ha="right", fontsize=fs.SMALL_PT)
        ax.set_xlim(-0.5, len(BANDS) - 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"({'abcd'[k]}) {d['label']}", loc="left", fontweight="bold", fontsize=fs.SMALL_PT)
    axes[0].set_ylabel("Replace − fitted line (points)")
    fig.supxlabel("Distance of the target from the boundary (decades)", fontsize=fs.BASE_PT, fontweight="bold")
    return fig


def logistic_slopes(x, far, W, iters=30, ridge=1e-3):
    """Weighted logistic regression far ~ a + b x, one fit per row of W; returns b per row. Copied from
    jared/analysis/curve_vs_line.py (origin/jared-plato-bridge) so the slope is the same statistic."""
    a, b = np.zeros(len(W)), np.zeros(len(W))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a[:, None] + b[:, None] * x[None, :])))
        r, v = W * (far[None, :] - p), W * p * (1 - p)
        g_a, g_b = r.sum(1), (r * x).sum(1) - ridge * b
        h_aa, h_ab, h_bb = v.sum(1), (v * x).sum(1), (v * x * x).sum(1) + ridge
        det = h_aa * h_bb - h_ab ** 2
        a += (h_bb * g_a - h_ab * g_b) / det
        b += (h_aa * g_b - h_ab * g_a) / det
    return b


def slope_data():
    run, sc = load_scored("main")
    ts = run.targets("replace")
    eff = sc.eff(ts)
    samples = {}
    for arm in ("replace", "fitline"):
        y = run.Y(arm, ts)
        t_idx, i_idx = np.nonzero(run.keep[None, :] & np.isfinite(y))
        samples[arm] = logistic_slopes(eff[t_idx, i_idx], (y[t_idx, i_idx] > 0).astype(float), sc.W[:, i_idx])
    stats = {a: rc.Stat.of(s) for a, s in samples.items()}
    ratio = rc.Stat.of(samples["replace"] / samples["fitline"])
    pack = lambda s: {"est": s.est, "lo": s.lo, "hi": s.hi}
    return {"replace": pack(stats["replace"]), "fitline": pack(stats["fitline"]), "ratio": pack(ratio)}


def fig_boundary_slope(data):
    fs.use()
    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    for i, (arm, color) in enumerate((("fitline", fs.COLOR["line"]), ("replace", fs.COLOR["method"]))):
        d = data[arm]
        fs.point_interval(ax, i, d["est"], d["lo"], d["hi"], color, horizontal=False)
    ax.set_xticks([0, 1], ["Fitted line", "Replace"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("Boundary slope (per decade)")
    ax.grid(axis="x", visible=False)
    r = data["ratio"]
    ax.text(0.5, 0.06, f"ratio {r['est']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]", transform=ax.transAxes,
            ha="center", fontsize=fs.SMALL_PT, color=fs.SECONDARY)
    return fig


# ------------------------------------------------------------------------------------------------ 3. phrase-steer

def phrase_data(path=PHRASE):
    res = json.loads(Path(path).read_text())["results"]
    out = {}
    for h, name in (("H1", "H1 life events"), ("H2", "H2 explicit numbers"), ("H3", "H3 vague")):
        r = res[h]
        out[h] = {"label": name, "n_items": r["n_items"], "push": (r["push"]["mean"], *r["push"]["ci"]),
                  "null_odd_y": r["nulls"]["odd_y"], "null_mean": r["nulls"]["mean"]}
    return out


def fig_phrase_steer(data):
    fs.use()
    fig, ax = plt.subplots(figsize=(fs.APPENDIX_W, 2.8))
    rng = np.random.default_rng(0)
    for i, d in enumerate(data.values()):
        jitter = rng.uniform(-0.12, 0.12, len(d["null_odd_y"]))
        ax.plot(i - 0.3 + jitter, d["null_odd_y"], "o", color=fs.COLOR["null"], ms=5, mec="white", mew=0.5, zorder=3)
        est, lo, hi = d["push"]
        fs.point_interval(ax, i + 0.15, est, lo, hi, fs.COLOR["method"], horizontal=False)
    ax.axhline(0, color=fs.INK, lw=0.8)
    ax.set_xticks(range(len(data)), [f"{d['label']}\n({d['n_items']} items)" for d in data.values()])
    ax.set_xlim(-0.7, len(data) - 0.4)
    ax.set_ylabel("Odd y (logits)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([0], [0], marker="o", color=fs.COLOR["null"], ls="none", ms=5),
               plt.Line2D([0], [0], marker="o", color=fs.COLOR["method"], ls="none", ms=fs.MS_POINT, mec="white")]
    ax.legend(handles, ["Null direction (9 per hypothesis)", "Trend push, 95% interval"], loc="upper right",
              fontsize=fs.SMALL_PT)
    return fig


# ------------------------------------------------------------------------------------------------ 4. second model

def second_model_data(phi4_card=PHI4_CARD):
    gemma, phi = card("main"), json.loads(Path(phi4_card).read_text())
    return {name: {arm: interval(c["arms"][arm]["follows"]) for arm in ("none", "replace", "text")}
            for name, c in (("Gemma 4 31B", gemma), ("phi-4", phi))}


def fig_second_model(data):
    fs.use()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    arms = [("none", "No edit", fs.COLOR["none"]), ("replace", "Replace", fs.COLOR["method"]),
            ("text", "Text rewrite", fs.COLOR["text"])]
    width = 0.26
    for i, d in enumerate(data.values()):
        for j, (arm, _, color) in enumerate(arms):
            est, lo, hi = d[arm]
            fs.point_interval(ax, i + (j - 1) * width, 100 * est, 100 * lo, 100 * hi, color, horizontal=False)
    ax.axhline(50, color=fs.SECONDARY, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xticks(range(len(data)), list(data))
    ax.set_xlim(-0.55, len(data) - 0.45)
    ax.set_ylim(40, 101)
    ax.set_ylabel("Answers following the target (%)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([0], [0], marker="o", color=c, ls="none", ms=5) for _, _, c in arms]
    ax.legend(handles, [n for _, n, _ in arms], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.14),
              fontsize=fs.SMALL_PT, columnspacing=0.8, handletextpad=0.2)
    return fig


# ------------------------------------------------------------------------------------------------ main

def build(only, phi4_card):
    """Return {name: (figure, plotted numbers)} for the requested figures."""
    figs = {}
    if "transfer" in only:
        d = transfer_data()
        figs["fig_transfer"] = (fig_transfer(d), d)
    if "bands" in only:
        d = bands_data()
        figs["fig_curve_line_bands"] = (fig_curve_line_bands(d), d)
    if "slope" in only:
        d = slope_data()
        figs["fig_boundary_slope"] = (fig_boundary_slope(d), d)
    if "phrase" in only:
        d = phrase_data()
        figs["fig_phrase_steer"] = (fig_phrase_steer(d), d)
    if "second_model" in only:
        d = second_model_data(phi4_card)
        figs["fig_second_model"] = (fig_second_model(d), d)
    return figs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phi4-card", type=Path, default=PHI4_CARD, help="phi-4 report card JSON (main-protocol run)")
    p.add_argument("--only", default="transfer,bands,slope,phrase,second_model")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    numbers = {}
    for name, (fig, d) in build(args.only.split(","), args.phi4_card).items():
        fs.save(fig, OUT / name)
        plt.close(fig)
        numbers[name] = d
        print("wrote", OUT / name)
    path = OUT / "numbers.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **numbers}, indent=1))


if __name__ == "__main__":
    main()
