"""Figures and numbers for the main-run explainer (index.html next to this file).

Reads Alan's main run (Gemma 4 31B, thinking off, 2026-12-04) from ../data/hf_main (download: see index.html,
"Reproduce") and the report cards in ../reports, scored with the frozen rules (RULES_DRAFT.md v3). Uses
report_card.py's Run/Scorer, so every share is defined exactly as in the card. Writes PNGs, numbers.json and
examples.json to figs/. Run from anywhere: python make_figs.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ME = Path(__file__).resolve().parent.parent
RUN = ME / "data/hf_main/steering/results/main_20261204"
REP = ME / "reports"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ME))
import report_card as rc  # noqa: E402

INK, MUTED, RULE = "#1A242D", "#56636E", "#D6DDE2"
# reference categorical palette (dataviz skill), assigned by family, fixed order
C = {"centroid": "#257de0", "line": "#f47230", "patch": "#00b894", "fitted": "#f2a600", "text": "#6a4ce2",
     "none": "#8a949c", "null": "#c3cad0"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": RULE, "axes.linewidth": 1, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})

card = json.loads((REP / "main_20261204.json").read_text())
c56 = json.loads((REP / "main_20261204_c5c6.json").read_text())
run = rc.Run(RUN, "m1", 20, subset="all")
S = rc.Scorer(run, 2000, 0, 0.2)
TS = run.targets("replace")
NUM: dict = {}


def hits(arm, ts=TS, keep=None):
    y = run.Y(arm, ts)
    ok = S.counted(ts, keep, y)
    return ((y > 0) == (S.eff(ts) > 0)), ok


def share(arm, mask=None, ts=TS, keep=None):
    h, ok = hits(arm, ts, keep)
    if mask is not None:
        ok = ok & mask
    return float((h & ok).sum() / ok.sum()), int(ok.sum())


def boot(arm, mask_fn, ts=TS):
    """follows share with a pair-bootstrap CI (same weights as the card) restricted to a mask."""
    h, ok = hits(arm, ts)
    ok = ok & mask_fn
    num, den = (h & ok).sum(0).astype(float), ok.sum(0).astype(float)
    est = num.sum() / den.sum()
    b = (S.W @ num) / (S.W @ den)
    return est, *np.nanquantile(b, [0.025, 0.975])


nulls = {f: run.nulls(p) for f, p in rc.NULL_FAMILIES.items()}

# ---------------------------------------------------------------- Fig A: where the horizon is held (donor patch)
yd = run.donor["mirror"]
valid = run.half & np.isfinite(yd) & ((yd > 0) != (run.y0 > 0))
prof = {}
for where in ("all", "number", "last"):
    pts = sorted((L, float(((y > 0) == (yd > 0))[valid & np.isfinite(y)].mean()))
                 for (a, L, w, x), y in run.patch.items() if a == "mirror" and w == where and x == 1.0)
    prof[where] = pts
NUM["patch_profile"] = prof
NUM["patch_valid_n"] = int(valid.sum())
fig, ax = plt.subplots(figsize=(8.2, 3.6))
lab = {"all": "all horizon tokens", "number": "the number's tokens only", "last": 'the last token (" years") only'}
col = {"all": INK, "number": C["fitted"], "last": C["centroid"]}
for w in ("all", "number", "last"):
    L, v = zip(*prof[w])
    ax.plot(L, 100 * np.array(v), "-o", color=col[w], lw=2, ms=4 if w == "all" else 6, label=lab[w])
ax.axvline(20, color=C["centroid"], lw=1, ls=":")
ax.text(20.6, 50, "centroid edit\nsite (L20)", color=MUTED, fontsize=9, va="center")
ax.set_xlabel("layer patched (of 60)")
ax.set_ylabel("answer follows the donor (%)")
ax.set_ylim(-4, 104)
ax.legend(loc="lower left", fontsize=9)
ax.set_title("Patching in a mirror prompt's activations: which tokens hold the horizon, layer by layer",
             fontsize=11, loc="left")
fig.savefig(OUT / "fig_patch_layers.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig B: arms vs nulls (C1, C2, C4, C5, C6)
rows = [("text rewrite (ceiling)", "text", card, "text"), ("per-prompt patch", "own", card, "patch"),
        ("centroid replace (headline)", "replace", card, "centroid"), ("centroid moveto", "moveto", card, "centroid"),
        ("replace, leave-one-out", "loo", c56, "centroid"), ("fitted straight line", "fitline", card, "line"),
        ("line, size-matched", "lineto_m", card, "line"), ("CAA direction", "dirto_caa", c56, "fitted"),
        ("probe direction", "dirto_probe", c56, "fitted"), ("no edit", "none", card, "none")]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
for i, (name, arm, src, fam) in enumerate(rows):
    f = src["arms"][arm]["follows"]
    ax.plot([100 * f["lo"], 100 * f["hi"]], [i, i], color=C[fam], lw=2.5, solid_capstyle="round")
    ax.plot(100 * f["est"], i, "o", color=C[fam], ms=8, mec="white", mew=1.5)
    ax.text(100 * f["hi"] + 1.2, i, f"{100 * f['est']:.1f}%", va="center", fontsize=9, color=INK)
# null draws as a band row
y_null = len(rows)
draws = {}
for k, (fam, lab_) in enumerate((("random (replace-sized)", "random, replace-sized"),
                                 ("shuffled curve (replace form)", "shuffled curve, replace form"))):
    v = [100 * share(n)[0] for n in nulls[fam]]
    draws[fam] = v
    yy = y_null + k
    ax.plot(v, np.full(len(v), yy) + np.linspace(-0.12, 0.12, len(v)), "o", color=C["null"], ms=5, mec="white", mew=0.5)
    ax.text(max(v) + 1.2, yy, f"19 draws, max {max(v):.1f}%", va="center", fontsize=9, color=MUTED)
    rows.append((f"null: {lab_}", None, None, "null"))
NUM["null_draws"] = draws
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.invert_yaxis()
ax.axvline(50, color=RULE, lw=1)
ax.set_xlim(40, 102)
ax.set_xlabel("answer follows the target horizon (%), 70 pairs, 95% CI")
ax.set_title("The centroid edit steers like a rewritten prompt; the nulls do not", fontsize=11, loc="left")
fig.savefig(OUT / "fig_arms.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig C: push check (C3)
d = card["diffs"]
low = card["splits"]["far share when the target says far fits (low-return / high-return)"]
cs = card["splits"]["crossing / same-side"]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True)
arms_c3 = [("text rewrite", "text", "text"), ("per-prompt patch", "own", "patch"), ("centroid replace", "replace", "centroid"),
           ("fitted line", "fitline", "line"), ("no edit", "none", "none")]
for i, (name, arm, fam) in enumerate(arms_c3):
    a = low[arm][0]
    b = cs[arm][1]
    for ax, s in ((axs[0], a), (axs[1], b)):
        ax.plot([100 * s["lo"], 100 * s["hi"]], [i, i], color=C[fam], lw=2.5, solid_capstyle="round")
        ax.plot(100 * s["est"], i, "o", color=C[fam], ms=8, mec="white", mew=1.5)
        ax.text(100 * s["hi"] + 1.5, i, f"{100 * s['est']:.1f}%", va="center", fontsize=9)
axs[0].set_yticks(range(len(arms_c3)), [a[0] for a in arms_c3])
axs[0].invert_yaxis()
axs[0].set_xlim(-2, 40)
axs[0].set_xlabel("far share (%)")
axs[0].set_title("(a) low-return prompts, targets\nwhere far fits: should stay low", fontsize=10, loc="left")
axs[1].set_xlim(70, 102)
axs[1].set_xlabel("keep their side (%)")
axs[1].set_title("(b) targets on the same side as the\nprompt's own horizon: should keep it", fontsize=10, loc="left")
fig.suptitle("It moves the horizon, not a general push toward \"far\"", x=0.01, y=1.1, ha="left", fontsize=11)
fig.savefig(OUT / "fig_push.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig D: psychometric curve vs effective distance
E = S.eff(TS)
bins = np.round(np.arange(-2.45, 2.46, 0.1), 2)
centers = (bins[:-1] + bins[1:]) / 2
fig, ax = plt.subplots(figsize=(8.2, 3.8))
psy = {}
for name, arm, fam in (("no edit", "none", "none"), ("text rewrite", "text", "text"),
                       ("centroid replace", "replace", "centroid"), ("fitted line", "fitline", "line")):
    y = run.Y(arm, TS)
    ok = np.isfinite(y) & run.keep[None, :]
    far = y > 0
    v, xs = [], []
    for lo, hi, cx in zip(bins[:-1], bins[1:], centers):
        m = ok & (E >= lo) & (E < hi)
        if m.sum() >= 40:
            v.append(100 * far[m].mean())
            xs.append(cx)
    psy[arm] = list(zip(map(float, xs), map(float, v)))
    ax.plot(xs, v, "-", color=C[fam], lw=2.2 if arm != "none" else 1.6, label=name)
ax.axvline(0, color=MUTED, lw=1, ls=":")
ax.axvspan(-0.2, 0.2, color=RULE, alpha=0.5, lw=0)
ax.text(0.25, 8, "not counted\n(|l| < 0.2)", fontsize=8.5, color=MUTED)
ax.set_xlabel("target horizon relative to the far option's delay, log10 (> 0: far pays out within the horizon)")
ax.set_ylabel("chooses far (%)")
ax.set_ylim(-3, 103)
ax.legend(loc="upper left", fontsize=9)
ax.set_title("Choice as a function of the target: the line is right far from the boundary, blurry near it",
             fontsize=11, loc="left")
NUM["psychometric"] = psy
fig.savefig(OUT / "fig_psychometric.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig E: follows by distance from the boundary
edges = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 3.0)]
dist = {}
fig, ax = plt.subplots(figsize=(8.2, 3.4))
for name, arm, fam in (("text rewrite", "text", "text"), ("centroid replace", "replace", "centroid"),
                       ("per-prompt patch", "own", "patch"), ("fitted line", "fitline", "line"), ("no edit", "none", "none")):
    v = []
    for lo, hi in edges:
        m = (np.abs(E) >= lo) & (np.abs(E) < hi)
        v.append(boot(arm, m))
    dist[arm] = [list(map(float, x)) for x in v]
    xs = np.arange(len(edges)) + {"text": -0.2, "replace": -0.1, "own": 0, "fitline": 0.1, "none": 0.2}[arm]
    est = 100 * np.array([x[0] for x in v])
    ax.vlines(xs, 100 * np.array([x[1] for x in v]), 100 * np.array([x[2] for x in v]), color=C[fam], lw=2)
    ax.plot(xs, est, "o", color=C[fam], ms=7, mec="white", mew=1.2, label=name)
NUM["by_distance"] = {"edges": edges, **dist}
NUM["by_distance_n"] = [int((hits("replace")[1] & (np.abs(E) >= lo) & (np.abs(E) < hi)).sum()) for lo, hi in edges]
ax.set_xticks(range(len(edges)), [f"{lo}–{hi}" if hi < 3 else f"≥ {lo}" for lo, hi in edges])
ax.set_xlabel("distance of the target from the decision boundary (decades)")
ax.set_ylabel("follows (%)")
ax.set_ylim(40, 102)
ax.legend(ncol=5, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.set_title("Where the curve beats the line: close to the boundary", fontsize=11, loc="left")
fig.savefig(OUT / "fig_distance.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig F: per target, with the text ceiling
per_t = {}
fig, ax = plt.subplots(figsize=(8.2, 3.6))
for name, arm, fam in (("text rewrite", "text", "text"), ("centroid replace", "replace", "centroid"),
                       ("fitted line", "fitline", "line"), ("no edit", "none", "none")):
    v = [100 * share(arm, ts=[t])[0] for t in TS]
    per_t[arm] = v
    ax.plot(TS, v, "-o", color=C[fam], lw=2, ms=4, label=name)
nv = np.array([[100 * share(n, ts=[t])[0] for t in TS] for n in nulls["random (replace-sized)"]])
ax.fill_between(TS, nv.min(0), nv.max(0), color=C["null"], alpha=0.6, lw=0, label="random nulls (range of 19)")
per_t["randrep_max"] = nv.max(0).tolist()
NUM["per_target"] = {"targets": TS, **per_t}
sec = ax.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
sec.set_xticks([0, 0.3, 0.7, 1, 1.3, 1.7, 2], ["1 y", "2 y", "5 y", "10 y", "20 y", "50 y", "100 y"])
sec.tick_params(colors=MUTED, labelsize=8.5)
ax.set_xlabel("target horizon, log10(years)")
ax.set_ylabel("follows (%)")
ax.set_ylim(40, 102)
ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5)
ax.set_title("Per target: the edit tracks the rewrite, including where the rewrite itself falls short",
             fontsize=11, loc="left", pad=22)
fig.savefig(OUT / "fig_per_target.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig G: crossing direction
cd = card["splits"]["crossing direction (toward far / toward near)"]
fig, ax = plt.subplots(figsize=(8.2, 2.9))
arms_g = [("text rewrite", "text", "text"), ("per-prompt patch", "own", "patch"),
          ("centroid replace", "replace", "centroid"), ("fitted line", "fitline", "line")]
for i, (name, arm, fam) in enumerate(arms_g):
    for j, mk in ((0, "o"), (1, "s")):
        s = cd[arm][j]
        yy = i + (-0.15 if j == 0 else 0.15)
        ax.plot([100 * s["lo"], 100 * s["hi"]], [yy, yy], color=C[fam], lw=2, alpha=0.9)
        ax.plot(100 * s["est"], yy, mk, color=C[fam], ms=7, mec="white", mew=1.2)
        ax.text(100 * s["hi"] + 1, yy, f"{'→ far' if j == 0 else '→ near'} {100 * s['est']:.1f}%", va="center", fontsize=8.5)
ax.set_yticks(range(len(arms_g)), [a[0] for a in arms_g])
ax.invert_yaxis()
ax.set_xlim(45, 112)
ax.set_xlabel("crossing pairs that follow (%): circle = answer should become far, square = should become near")
ax.set_title("Crossings by direction", fontsize=11, loc="left")
fig.savefig(OUT / "fig_direction.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig H: damage vs steering
dmg = run.meta["expm1"]["damage"]["arms"]
fig, ax = plt.subplots(figsize=(7.4, 4.0))
fam_of = {"own": "patch", "replace": "centroid", "moveto": "centroid", "fitline": "line", "lineto_m": "line",
          "randto0": "null", "shufto0": "null", "dirto_caa": "fitted", "dirto_caa_near_only": "fitted",
          "dirto_probe": "fitted", "dirto_probe_adj": "fitted"}
src_of = lambda a: c56 if a.startswith("dirto") else card  # noqa: E731
dpts = {}
DLAB = {"own": ("per-prompt patch", (-10, -16)), "replace": ("replace", (-4, 8)), "moveto": ("moveto", (8, -4)),
        "fitline": ("fitted line", (8, 2)), "lineto_m": ("line, size-matched", (8, -10)),
        "dirto_caa": ("CAA", (8, 2)), "dirto_caa_near_only": ("CAA near-only", (-30, 9)),
        "dirto_probe": ("probe", (8, 3)), "dirto_probe_adj": ("probe adj.", (8, -10)),
        "randto0": ("random null (draw 0)", (-60, 10)), "shufto0": ("shuffled null (draw 0)", (8, -10))}
for a, fam in fam_of.items():
    k = dmg[a]["kl_text_median_over_ref_median"]
    if a in src_of(a)["arms"]:
        f = 100 * src_of(a)["arms"][a]["follows"]["est"]
    else:
        f = 100 * share(a)[0]
    dpts[a] = (float(k), float(f))
    ax.plot(k, f, "o", color=C[fam], ms=9, mec="white", mew=1.5)
    nm, off = DLAB[a]
    ax.annotate(nm, (k, f), xytext=off, textcoords="offset points", fontsize=8.5, color=INK)
NUM["damage_vs_follows"] = dpts
ax.set_xlabel("downstream damage: median KL to the text rewrite, in units of a rewrite's own change")
ax.set_ylabel("follows (%)")
ax.set_title("Most steering for the least damage: the centroid edits sit with the patch", fontsize=11, loc="left")
fig.savefig(OUT / "fig_damage.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig I: curve geometry
cz = np.load(RUN / "centroids_m1.npz")
Cm, t = cz["L20"], cz["targets"]
X = np.c_[np.ones_like(t), t]
res = np.linalg.norm(Cm - X @ np.linalg.lstsq(X, Cm, rcond=None)[0], axis=1)
L20 = run.meta["expm1"]["L20"]
round_t = {0.0: "1.00", 0.3: "2.00", 1.0: "10.00", 2.0: "100.00"}
fig, ax = plt.subplots(figsize=(8.2, 3.2))
ax.bar(t, res, width=0.075, color=[C["line"] if round(x, 1) in round_t else C["null"] for x in t])
for x, s in round_t.items():
    ax.text(x, res[np.argmin(abs(t - x))] + 0.6, f"{s} y", ha="center", fontsize=8.5, color=INK)
ax.set_xlabel("target horizon, log10(years)")
ax.set_ylabel("distance of the centroid\nfrom the fitted line")
ax.set_ylim(0, 39)
ax.set_title(f"The curve is far from straight (the line explains {100 * (1 - L20['line_residual_share']):.0f}% of the "
             "centroids' spread); round numbers stick out", fontsize=11, loc="left")
NUM["geometry"] = {"line_residual": res.tolist(), "line_residual_share": L20["line_residual_share"],
                   "pc_share": L20["pc_variance_share"][:5],
                   "step_replace": float(np.mean(list(L20["replace_mean_norm_by_target"].values()))),
                   "step_moveto": float(np.mean(list(L20["moveto_mean_norm_by_target"].values()))),
                   "fitted_cos_with_line": L20["fitted_direction_cosine_with_line"]}
fig.savefig(OUT / "fig_geometry.png")
plt.close(fig)

# ---------------------------------------------------------------- qualitative: what the edited model says
items = run.items
gens = {(x["arm"], x["layer"]): x["replies"] for x in map(json.loads, open(RUN / "generation.jsonl"))}
U = gens[("unsteered", None)]
years = lambda s: [float(v.replace(",", "")) for v in re.findall(r"(\d[\d,]*\.?\d*)[\s-]*years?", s)]  # noqa: E731
q = {"replace": {"flips": 0, "cites_original": 0, "cites_target": 0},
     "text": {"flips": 0, "cites_original": 0, "cites_target": 0}}
consistency = {"far, pays after the stated horizon": 0, "near, far reachable in the stated horizon": 0,
               "near, far not reachable (consistent)": 0, "far, within the stated horizon (consistent)": 0}
examples = []
for tt in (0.4, 0.8, 1.2, 1.6, 2.0):
    for arm, key in (("replace", (f"m1:replace:+{tt:.1f}", 20)), ("text", (f"m1:text:+{tt:.1f}", None))):
        for k, r in enumerate(gens[key]):
            if r is None or r["choice"] == U[k]["choice"]:
                continue
            h, dfar = float(items[k]["horizon"].split()[0]), items[k]["d_far"]
            c = years(r["answer"])
            q[arm]["flips"] += 1
            q[arm]["cites_original"] += any(abs(v - h) / h < 0.02 for v in c)
            q[arm]["cites_target"] += any(v > 0 and abs(np.log10(v) - tt) < 0.06 for v in c)
            if arm == "replace":
                if r["choice"] == "far":
                    consistency["far, pays after the stated horizon" if dfar > h else
                                "far, within the stated horizon (consistent)"] += 1
                else:
                    consistency["near, far reachable in the stated horizon" if dfar <= h else
                                "near, far not reachable (consistent)"] += 1
                tx = gens[(f"m1:text:+{tt:.1f}", None)][k]
                examples.append({"t": tt, "uid": items[k]["uid"], "horizon": items[k]["horizon"], "d_far": dfar,
                                 "target_years": round(10 ** tt, 2), "unsteered": U[k]["answer"],
                                 "replace": r["answer"], "text": tx["answer"], "choice_u": U[k]["choice"],
                                 "choice_r": r["choice"], "choice_t": tx["choice"]})
NUM["qualitative"] = {"counts": q, "replace_flip_consistency": consistency, "n_examples": len(examples)}
(OUT / "examples.json").write_text(json.dumps(examples, indent=1))

# headline numbers for the page
NUM["gates"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("arms", "by_arm")} for k, v in card["gates"].items()}
NUM["c5"] = {a: c56["arms"][a]["follows"] for a in ("dirto_caa", "dirto_caa_near_only", "dirto_probe", "dirto_probe_adj")}
(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
print("wrote", sorted(p.name for p in OUT.iterdir()))
print(json.dumps(NUM["qualitative"], indent=1))
