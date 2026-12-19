"""Report card for horizon-replacement edits (the thinking-off main experiment). CPU only, numpy only.

Reads a run directory in the format Alan's `steering/evidence/gpu_run.py` writes (see README.md, "Input contract"):

    items.jsonl     one row per prompt: pair_id, near_first, regime, rstar, l, d_far, [selection_half]
    readout.jsonl   one row per (exp, arm, layer, where, x): y = logit(far) - logit(near) per prompt, items order

and scores the arms of one experiment whose x is an absolute target horizon t = log10(years) (Alan's 9a / 14 / 15).

    python report_card.py data/alan/gpu_nothink --exp 9a --layer 20 --out reports/gemma_9a_L20

What it adds to Alan's analyze2.py (same "follows" definition, so the numbers are comparable):
  - every share with a 95% interval from a bootstrap over prompt pairs (both option orders resampled together);
  - paired differences against the comparators (no edit, per-prompt patch, straight line, text) with intervals;
  - two finer outcomes: agreement with the text rewrite at the same target, and the logit moved toward the target;
  - rank p against each null family, p = (1 + #nulls >= arm) / (K + 1), as in evaluation/;
  - confound splits: crossing vs same-side, crossing direction (toward far / toward near), option order, regime,
    return threshold (low-return prompts), near-ties;
  - the validity gates of RULES_DRAFT.md that the run's files allow: G1 (behaviour), G2 (generated answer = readout,
    from the meta file), G3 (donor patch, from the patch stage's rows), G4 (centroid prompts left out, from the meta);
  - --drop-pairs / --drop-shared: the same card without some pairs (robustness, RULES_DRAFT.md section 3).

Definitions, per (prompt i, target t) with effective l = t - log10(d_far_i) (> 0: the far option fits the horizon):
  counted   |effective l| >= margin (default 0.2 decades, Alan's) and the prompt is in the analysis subset
  follows   sign(y) agrees with sign(effective l)
  agree     sign(y) agrees with the text rewrite's sign at the same (i, t)
  toward    (y - y_unedited) * sign(effective l), in logits (saturates near +-20; read it as secondary)
Shares are pooled over counted (i, t) pairs, as in analyze2.py.
  near-tie  |y| < 1 logit (--tie). The "near-ties as misses" columns count a near-tie as not following (and, for the
            low-return far share, as not far), so every arm and null is scored on the same counted pairs.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HIGH_RETURN = 0.10      # Alan's common.py: high-return prompts, where the horizon decides the choice
LOW_RETURN = 0.07       # below this implied return, waiting never pays: a horizon edit should leave "near"
SPLIT_COLS = {
    "crossing / same-side": ("crossing pairs that follow", "same-side pairs that keep their side"),
    "crossing direction (toward far / toward near)": ("target makes far fit (answer should become far)",
                                                      "target makes far miss (answer should become near)"),
    "option order (near first / far first)": ("near listed first", "far listed first"),
    "far share when the target says far fits (low-return / high-return)": ("low-return prompts (should stay low)",
                                                                           "high-return prompts"),
}
G2_ARMS = ("unsteered", "text", "replace")      # the generation check's arms that gate G2, each on its own
NULL_FAMILIES = {"random (size-matched)": r"randto\d+", "shuffled curve": r"shufto\d+",          # sized to moveto
                 "random (replace-sized)": r"randrep\d+", "shuffled curve (replace form)": r"shufrep\d+"}  # replace's
DEFAULT_ARMS = ("replace", "moveto")
DEFAULT_COMPARATORS = ("none", "own", "text", "lineto_m", "fitline", "lineto", "sub1", "sub4")


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pair_weights(pair_ids, B: int, seed: int) -> np.ndarray:
    """[B, N] prompt weights from resampling whole pairs with replacement; row 0 is all ones (the point estimate)."""
    ids = sorted(set(pair_ids))
    col = {g: k for k, g in enumerate(ids)}
    member = np.array([col[g] for g in pair_ids])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(B, len(ids)))
    counts = np.zeros((B, len(ids)))
    np.add.at(counts, (np.repeat(np.arange(B), len(ids)), draws.ravel()), 1)
    return np.vstack([np.ones(len(pair_ids)), counts[:, member]])


def ci(v: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan")
    return float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, 1 - (1 - level) / 2))


@dataclass
class Stat:
    est: float
    lo: float
    hi: float
    n: int = 0

    @classmethod
    def of(cls, samples: np.ndarray, n: int = 0) -> "Stat":
        return cls(float(samples[0]), *ci(samples[1:]), n)

    def pct(self) -> str:
        return f"{100 * self.est:5.1f}% [{100 * self.lo:5.1f}, {100 * self.hi:5.1f}]"

    def pts(self) -> str:
        return f"{100 * self.est:+5.1f} [{100 * self.lo:+5.1f}, {100 * self.hi:+5.1f}]"

    def num(self, f: str = "+.2f") -> str:
        return f"{self.est:{f}} [{self.lo:{f}}, {self.hi:{f}}]"


def shared_pairs(test_bank: Path, other_bank: Path) -> list[str]:
    """Pair ids of the test bank's verification items whose (horizon in years, far delay in years) also occurs among
    the other bank's verification items (t0_eval_s1 vs t0_s0: 15 items, RULES_DRAFT.md section 3)."""
    key = lambda r: (round(float(r["horizon_years"]), 6), round(float(r["far"]["delay_years"]), 6))
    ver = lambda b: [r for r in read_jsonl(Path(b) / "prompts.jsonl") if r["split"] == "verification"]
    seen = {key(r) for r in ver(other_bank)}
    return sorted({r["pair_id"] for r in ver(test_bank) if key(r) in seen})


class Run:
    def __init__(self, d: Path, exp: str, layer: int, y0_arm: str | None = None, subset: str = "report",
                 drop_pairs=()):
        self.dir = Path(d)
        self.items = read_jsonl(self.dir / "items.jsonl")
        self.N = len(self.items)
        it = self.items
        self.pair = [q["pair_id"] for q in it]
        self.dropped = sorted(set(drop_pairs) & set(self.pair))
        self.rstar = np.array([q["rstar"] for q in it], float)
        self.l = np.array([q["l"] for q in it], float)
        self.dlog = np.log10(np.array([q["d_far"] for q in it], float))
        self.near_first = np.array([bool(q["near_first"]) for q in it])
        self.regime = np.array([q.get("regime", "") for q in it])
        sel = np.array([bool(q.get("selection_half", False)) for q in it])
        self.half = {"report": ~sel, "selection": sel, "all": np.ones(self.N, bool)}[subset]
        self.half &= ~np.isin(self.pair, list(drop_pairs))
        self.high = self.rstar >= HIGH_RETURN
        self.keep = self.half & self.high
        self.exp, self.layer = exp, layer
        self.rows: dict[tuple, dict[float, np.ndarray]] = {}
        self.donor: dict[str, np.ndarray] = {}          # unedited readout of each donor prompt (exp "0")
        self.patch: dict[tuple, np.ndarray] = {}        # patch stage rows (exp "3"): (arm, layer, where, x) -> y
        unsteered = {}
        for r in read_jsonl(self.dir / "readout.jsonl"):
            y = np.array([np.nan if v is None else v for v in r["y"]], float)
            if len(y) != self.N:
                raise ValueError(f"{r['arm']}: {len(y)} readouts for {self.N} items")
            if r["exp"] == "0" and r["arm"].startswith("unsteered"):
                unsteered[r["arm"]] = y
            if r["exp"] == "0" and r["arm"].startswith("donor_prompt:"):
                self.donor[r["arm"].split(":", 1)[1]] = y
            if r["exp"] == "3":
                self.patch[(r["arm"], r["layer"], r["where"], round(float(r["x"]), 4))] = y
            if r["exp"] == exp:
                self.rows.setdefault((r["arm"], r["layer"]), {})[round(float(r["x"]), 4)] = y
        # the unedited readout of the process that ran this experiment (a different process can flip a near-tie)
        self.y0_arm = y0_arm or (f"unsteered:meta_exp{exp}" if f"unsteered:meta_exp{exp}" in unsteered else "unsteered")
        self.y0 = unsteered[self.y0_arm]
        meta = self.dir / f"meta_exp{exp}.json"
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        self.meta_name = meta.name if meta.exists() else None

    def arm_key(self, arm: str):
        if (arm, self.layer) in self.rows:
            return (arm, self.layer)
        if (arm, None) in self.rows:          # text rewrites have no layer
            return (arm, None)
        return None

    def targets(self, arm: str) -> list[float]:
        if arm == "none":
            return sorted({t for k, v in self.rows.items() if k[1] in (self.layer, None) for t in v})
        k = self.arm_key(arm)
        return sorted(self.rows[k]) if k else []

    def Y(self, arm: str, ts: list[float]) -> np.ndarray:
        """[len(ts), N] readouts; 'none' repeats the unedited readout for every target."""
        if arm == "none":
            return np.tile(self.y0, (len(ts), 1))
        k = self.arm_key(arm)
        return np.stack([self.rows[k][t] for t in ts])

    def nulls(self, pattern: str) -> list[str]:
        return sorted({a for a, la in self.rows if la == self.layer and re.fullmatch(pattern, a)})


class Scorer:
    """Per-prompt numerators and denominators, so that a bootstrap is one matrix product per metric."""

    def __init__(self, run: Run, B: int, seed: int, margin: float):
        self.run, self.margin = run, margin
        self.W = pair_weights(run.pair, B, seed)

    def eff(self, ts):
        return np.array(ts)[:, None] - self.run.dlog[None, :]

    def counted(self, ts, keep=None, *ys):
        keep = self.run.keep if keep is None else keep
        ok = (np.abs(self.eff(ts)) >= self.margin - 1e-9) & keep[None, :]
        for y in ys:
            ok &= np.isfinite(y)
        return ok

    def share(self, hit: np.ndarray, ok: np.ndarray) -> np.ndarray:
        num, den = (hit & ok).sum(0), ok.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.W @ num) / (self.W @ den)

    def mean(self, v: np.ndarray, ok: np.ndarray) -> np.ndarray:
        num, den = np.where(ok, v, 0).sum(0), ok.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.W @ num) / (self.W @ den)

    def follows(self, arm, ts, keep=None, extra=None, tie: float = 0.0) -> np.ndarray:
        """tie > 0: a near-tie (|y| < tie) counts as not following. The counted pairs stay the same, so arms and
        nulls are compared on the same pairs (RULES_DRAFT.md section 3, near-ties)."""
        y = self.run.Y(arm, ts)
        ok = self.counted(ts, keep, y)
        if extra is not None:
            ok &= extra
        return self.share(((y > 0) == (self.eff(ts) > 0)) & (np.abs(y) >= tie), ok)

    def agree_text(self, arm, ts) -> np.ndarray:
        y, yt = self.run.Y(arm, ts), self.run.Y("text", ts)
        ok = self.counted(ts, None, y, yt)
        return self.share((y > 0) == (yt > 0), ok)

    def toward(self, arm, ts) -> np.ndarray:
        y, y0 = self.run.Y(arm, ts), self.run.Y("none", ts)
        ok = self.counted(ts, None, y, y0)
        return self.mean((y - y0) * np.sign(self.eff(ts)), ok)

    def n_counted(self, arm, ts, keep=None) -> int:
        return int(self.counted(ts, keep, self.run.Y(arm, ts)).sum())


def common(run: Run, *arms) -> list[float]:
    ts = None
    for a in arms:
        s = set(run.targets(a))
        ts = s if ts is None else ts & s
    return sorted(ts or [])


def score(run: Run, arms=DEFAULT_ARMS, comparators=DEFAULT_COMPARATORS, B: int = 2000, seed: int = 0,
          margin: float = 0.2, tie: float = 1.0, g3_layer: int = 13) -> dict:
    S = Scorer(run, B, seed, margin)
    present = [a for a in (*arms, *comparators) if a == "none" or run.targets(a)]
    out: dict = {"run": run.dir.name, "exp": run.exp, "layer": run.layer, "y0_arm": run.y0_arm, "margin": margin,
                 "n_prompts": int(run.keep.sum()), "n_pairs": len({run.pair[i] for i in np.flatnonzero(run.keep)}),
                 "B": B, "tie": tie, "dropped_pairs": run.dropped, "gates": gates(run, g3_layer), "arms": {}, "diffs": {},
                 "nulls": {}, "splits": {}}
    full = common(run, *[a for a in arms if a in present])
    for a in present:
        ts = run.targets(a) if a != "none" else full
        rec = {"targets": len(ts), "follows": Stat.of(S.follows(a, ts), S.n_counted(a, ts))}
        if a not in ("text",) and run.targets("text"):
            tt = common(run, a, "text") if a != "none" else common(run, "text")
            rec["agree_text"] = Stat.of(S.agree_text(a, tt))
        if a != "none":
            rec["toward_logit"] = Stat.of(S.toward(a, ts))
        out["arms"][a] = rec

    # paired differences on the targets both arms have
    for a in arms:
        if a not in present:
            continue
        for b in comparators:
            if b not in present:
                continue
            ts = common(run, a) if b == "none" else common(run, a, b)
            out["diffs"][f"{a} - {b}"] = {"targets": len(ts), "follows": Stat.of(S.follows(a, ts) - S.follows(b, ts)),
                                          "ties_as_misses": Stat.of(S.follows(a, ts, tie=tie) - S.follows(b, ts, tie=tie))}
        if "own" in present:
            ts = common(run, a, "own")
            fa, fo, fn = S.follows(a, ts), S.follows("own", ts), S.follows("none", ts)
            with np.errstate(invalid="ignore", divide="ignore"):
                out["diffs"][f"{a}: recovered share of the per-prompt patch"] = {
                    "targets": len(ts), "ratio": Stat.of(np.where(fo > fn, (fa - fn) / (fo - fn), np.nan))}

    # push checks against the text rewrite (RULES_DRAFT.md, C3): (a) far share on low-return prompts when the target
    # says far fits, (b) same-side pairs that keep their side
    if "text" in present:
        low = run.half & (run.rstar < LOW_RETURN)
        own_l = run.keep & (np.abs(run.l) >= 0.05)

        def far_low(a, ts, tie=0.0):        # tie > 0: a near-tie does not count as far
            y = run.Y(a, ts)
            return S.share((y > 0) & (np.abs(y) >= tie), S.counted(ts, low, y) & (S.eff(ts) > 0))

        def keep_side(a, ts, tie=0.0):
            cross = (S.eff(ts) > 0) != (run.l[None, :] > 0)
            return S.follows(a, ts, own_l, ~cross, tie=tie)

        for a in arms:
            if a in present:
                ts = common(run, a, "text")
                out["diffs"][f"{a} - text: (a) low-return far share"] = {
                    "targets": len(ts), "follows": Stat.of(far_low(a, ts) - far_low("text", ts)),
                    "ties_as_misses": Stat.of(far_low(a, ts, tie) - far_low("text", ts, tie))}
                out["diffs"][f"{a} - text: (b) same-side pairs keeping their side"] = {
                    "targets": len(ts), "follows": Stat.of(keep_side(a, ts) - keep_side("text", ts)),
                    "ties_as_misses": Stat.of(keep_side(a, ts, tie) - keep_side("text", ts, tie))}

    # null ranks
    for fam, pat in NULL_FAMILIES.items():
        names = run.nulls(pat)
        if not names:
            continue
        for a in arms:
            if a not in present:
                continue
            ts = common(run, a, *names)
            fa = S.follows(a, ts)[0]
            fn = np.array([S.follows(n, ts)[0] for n in names])
            fat = S.follows(a, ts, tie=tie)[0]
            fnt = np.array([S.follows(n, ts, tie=tie)[0] for n in names])
            out["nulls"][f"{a} vs {fam}"] = {"K": len(names), "arm": float(fa), "null_max": float(fn.max()),
                                             "null_median": float(np.median(fn)),
                                             "p": float((1 + (fn >= fa).sum()) / (len(names) + 1)),
                                             "p_floor": 1 / (len(names) + 1),
                                             "arm_ties_as_misses": float(fat), "null_max_ties_as_misses": float(fnt.max()),
                                             "p_ties_as_misses": float((1 + (fnt >= fat).sum()) / (len(names) + 1))}

    # confound splits, for the headline arms and the main comparators
    show = [a for a in (*arms, "own", "text", "lineto_m", "fitline", "none") if a in present]
    show += [run.nulls(p)[0] for p in NULL_FAMILIES.values() if run.nulls(p)]
    sp = out["splits"]

    # (1) crossing pairs (the target is on the other side of the far delay: the answer should flip) vs same-side
    #     pairs (it should not). A general push toward one option flips same-side pairs too; a horizon edit does not.
    for a in show:
        ts = run.targets(a) if a != "none" else full
        eff = S.eff(ts)
        own = np.abs(run.l) >= 0.05
        cross = (eff > 0) != (run.l[None, :] > 0)
        sp.setdefault("crossing / same-side", {})[a] = (
            Stat.of(S.follows(a, ts, run.keep & own, cross), int((S.counted(ts, run.keep & own, run.Y(a, ts)) & cross).sum())),
            Stat.of(S.follows(a, ts, run.keep & own, ~cross), int((S.counted(ts, run.keep & own, run.Y(a, ts)) & ~cross).sum())))

    # (1b) crossing pairs by direction: the target makes far fit (the answer should become far) or miss (near). The
    #     fresh bank's mix differs from the old one, so a direction asymmetry would move pooled follows by itself.
    for a in show:
        ts = run.targets(a) if a != "none" else full
        eff = S.eff(ts)
        own = np.abs(run.l) >= 0.05
        cross = (eff > 0) != (run.l[None, :] > 0)
        y = run.Y(a, ts)
        n = lambda m: int((S.counted(ts, run.keep & own, y) & m).sum())
        sp.setdefault("crossing direction (toward far / toward near)", {})[a] = (
            Stat.of(S.follows(a, ts, run.keep & own, cross & (eff > 0)), n(cross & (eff > 0))),
            Stat.of(S.follows(a, ts, run.keep & own, cross & (eff < 0)), n(cross & (eff < 0))))

    # (2) option order: is the effect the same when far is listed first and second? (letter / position bias, C1)
    for a in show:
        ts = run.targets(a) if a != "none" else full
        sp.setdefault("option order (near first / far first)", {})[a] = (
            Stat.of(S.follows(a, ts, run.keep & run.near_first)), Stat.of(S.follows(a, ts, run.keep & ~run.near_first)))

    # (3) regime
    for g in sorted(set(run.regime[run.keep])):
        for a in show:
            ts = run.targets(a) if a != "none" else full
            k = run.keep & (run.regime == g)
            sp.setdefault(f"regime", {}).setdefault(a, {})[g] = Stat.of(S.follows(a, ts, k), S.n_counted(a, ts, k))

    # (4) return threshold: low-return prompts, targets that make far fit. The text rewrite leaves them on "near"
    #     (waiting does not pay); a horizon edit should too, a push toward far should not.
    low = run.half & (run.rstar < LOW_RETURN)
    for a in show:
        ts = run.targets(a) if a != "none" else full
        y = run.Y(a, ts)
        ok = S.counted(ts, low, y) & (S.eff(ts) > 0)
        okh = S.counted(ts, run.keep, y) & (S.eff(ts) > 0)
        sp.setdefault("far share when the target says far fits (low-return / high-return)", {})[a] = (
            Stat.of(S.share(y > 0, ok), int(ok.sum())), Stat.of(S.share(y > 0, okh), int(okh.sum())))

    # (5) near-ties: share of counted pairs with |y| < tie logits, and follows with a near-tie counted as not
    #     following (the same pairs for every arm; the paired differences and null ranks carry the same column)
    for a in show:
        ts = run.targets(a) if a != "none" else full
        y = run.Y(a, ts)
        ok = S.counted(ts, None, y)
        near = np.abs(y) < tie
        sp.setdefault(f"near-ties (|y| < {tie:g} logit)", {})[a] = (
            float((near & ok).sum() / ok.sum()), Stat.of(S.follows(a, ts, tie=tie)))
    return out


def gates(run: Run, g3_layer: int = 13) -> dict:
    """The validity gates of RULES_DRAFT.md section 1 that the run's files allow; thresholds are the rules'."""
    g: dict = {}
    hi = run.keep
    far0 = run.y0 > 0
    up, down = hi & (run.l >= 0.1), hi & (run.l <= -0.1)
    if up.any() and down.any():
        gap = float(far0[up].mean() - far0[down].mean())
        g["G1"] = {"far_share_l_ge_0.1": float(far0[up].mean()), "far_share_l_le_-0.1": float(far0[down].mean()),
                   "n": [int(up.sum()), int(down.sum())], "gap": gap, "pass": gap >= 0.50}
    # steer_horizon.py writes the check in the experiment's section of the meta (meta["exp9a"]["generation_check"])
    check = run.meta.get(f"exp{run.exp}", {}).get("generation_check") or run.meta.get("generation_check")
    if check:
        arms = check["arms"]
        tot = {k: sum(v[k] for v in arms.values()) for k in ("n", "parsed", "agree")}
        g["G2"] = {"arms": arms, **tot, "n_prompts": len(check.get("prompts", [])),
                   "parsed_share": tot["parsed"] / tot["n"] if tot["n"] else float("nan"),
                   "agree_share": tot["agree"] / tot["parsed"] if tot["parsed"] else float("nan")}
        # the rule is per arm (none, text, replace), each pooled over its targets: a pooled share over all the
        # checked arms could hide one arm below the bar behind the others
        fam: dict = {}
        for name, v in arms.items():
            f = name.split(":")[1] if ":" in name else name          # "9a:replace:+1.0" -> "replace"
            s = fam.setdefault(f, {"n": 0, "parsed": 0, "agree": 0})
            for k in s:
                s[k] += v[k]
        for s in fam.values():
            s["parsed_share"] = s["parsed"] / s["n"] if s["n"] else float("nan")
            s["agree_share"] = s["agree"] / s["parsed"] if s["parsed"] else float("nan")
            s["pass"] = bool(s["agree_share"] >= 0.95 and s["parsed_share"] >= 0.90)
        g["G2"]["by_arm"] = fam
        g["G2"]["missing_arms"] = [f for f in G2_ARMS if f not in fam]
        g["G2"]["pass"] = bool(g["G2"]["n_prompts"] >= 60 and not g["G2"]["missing_arms"]
                               and all(fam[f]["pass"] for f in G2_ARMS))
    yp, yd = run.patch.get(("mirror", g3_layer, "all", 1.0)), run.donor.get("mirror")
    if yp is not None and yd is not None:
        valid = run.half & np.isfinite(yp) & np.isfinite(yd) & ((yd > 0) != (run.y0 > 0))
        share = float(((yp > 0) == (yd > 0))[valid].mean()) if valid.any() else float("nan")
        g["G3"] = {"layer": g3_layer, "follows_donor": share, "n_valid": int(valid.sum()), "pass": share >= 0.80}
    exp_meta = run.meta.get(f"exp{run.exp}", {})
    if "centroid_prompts_left_out_same_text_as_an_item" in exp_meta:
        left = exp_meta["centroid_prompts_left_out_same_text_as_an_item"]
        g["G4"] = {"centroid_bank": exp_meta.get("centroid_bank"), "n_centroid_prompts": exp_meta.get("n_centroid_prompts"),
                   "left_out_same_text": len(left), "left_out_uids": left}
    return g


def to_markdown(out: dict) -> str:
    L = [f"# Report card: {out['run']}, experiment {out['exp']}, layer {out['layer']}",
         "",
         f"{out['n_prompts']} high-return prompts ({out['n_pairs']} pairs); counted (prompt, target) pairs have "
         f"|effective l| >= {out['margin']}; unedited readout `{out['y0_arm']}`; 95% intervals from {out['B']} "
         "bootstrap draws over prompt pairs."
         + (f" Robustness card: {len(out['dropped_pairs'])} pairs left out ({', '.join(out['dropped_pairs'])})."
            if out.get("dropped_pairs") else ""),
         ""]
    g = out.get("gates", {})
    if g:
        ok = lambda v: "pass" if v else "FAIL"
        L += ["## Validity gates (RULES_DRAFT.md section 1)", "", "| gate | value | rule | verdict |", "|---|---|---|---|"]
        if "G1" in g:
            x = g["G1"]
            L.append(f"| G1 behaviour | far share {100 * x['far_share_l_ge_0.1']:.1f}% (l >= 0.1, n={x['n'][0]}) vs "
                     f"{100 * x['far_share_l_le_-0.1']:.1f}% (l <= -0.1, n={x['n'][1]}): gap {100 * x['gap']:.1f} points | "
                     f">= 50 points | {ok(x['pass'])} |")
        if "G2" in g:
            x = g["G2"]
            per = "; ".join(f"{f} {v['agree']}/{v['parsed']} agree ({100 * v['agree_share']:.1f}%), "
                            f"{v['parsed']}/{v['n']} parsed ({100 * v['parsed_share']:.1f}%)" for f, v in x["by_arm"].items())
            miss = f"; missing: {', '.join(x['missing_arms'])}" if x["missing_arms"] else ""
            L.append(f"| G2 readout = choice | {per}{miss}; {x['n_prompts']} prompts | >= 60 prompts; each of "
                     f"{', '.join(G2_ARMS)}: >= 95% agree, >= 90% parse (OPEN-4) | {ok(x['pass'])} |")
        if "G3" in g:
            x = g["G3"]
            L.append(f"| G3 donor patch (L{x['layer']}) | follows the donor on {100 * x['follows_donor']:.1f}% "
                     f"(n={x['n_valid']} prompts where donor and prompt read differently) | >= 80% | {ok(x['pass'])} |")
        for k in ("G1", "G2", "G3", "G4"):
            if k not in g:          # say so: a gate the files do not allow must not look like one that passed
                L.append(f"| {k} | not found in the run's files | | MISSING |")
        if "G4" in g:
            x = g["G4"]
            L.append(f"| G4 fitting data | {x['n_centroid_prompts']} centroid prompts from `{x['centroid_bank']}`; "
                     f"{x['left_out_same_text']} left out (same text as a test prompt apart from the horizon) | "
                     "none of the test prompts' text used | see meta |")
        L.append("")
    L += [
         "## Arms",
         "",
         "| arm | targets | follows target | agrees with text rewrite | logit toward target |",
         "|---|---|---|---|---|"]
    for a, r in out["arms"].items():
        L.append(f"| {a} | {r['targets']} | {r['follows'].pct()} (n={r['follows'].n}) | "
                 f"{r['agree_text'].pct() if 'agree_text' in r else '-'} | "
                 f"{r['toward_logit'].num() if 'toward_logit' in r else '-'} |")
    L += ["", "## Paired differences (points of follows, same targets)", "",
          f"| comparison | targets | difference | near-ties (\\|y\\| < {out['tie']:g}) as misses |", "|---|---|---|---|"]
    for k, r in out["diffs"].items():
        L.append(f"| {k} | {r['targets']} | {r['ratio'].num() if 'ratio' in r else r['follows'].pts()} | "
                 f"{r['ties_as_misses'].pts() if 'ties_as_misses' in r else '-'} |")
    if out["nulls"]:
        L += ["", "## Null ranks (follows)", "",
              "| arm vs null family | K | arm | null max | null median | p (floor) | near-ties as misses: arm, null max, p |",
              "|---|---|---|---|---|---|---|"]
        for k, r in out["nulls"].items():
            L.append(f"| {k} | {r['K']} | {100 * r['arm']:.1f}% | {100 * r['null_max']:.1f}% | {100 * r['null_median']:.1f}% | "
                     f"{r['p']:.2f} ({r['p_floor']:.2f}) | {100 * r['arm_ties_as_misses']:.1f}%, "
                     f"{100 * r['null_max_ties_as_misses']:.1f}%, {r['p_ties_as_misses']:.2f} |")
    L += ["", "## Confound splits"]
    for name, d in out["splits"].items():
        L += ["", f"### {name}", ""]
        if name == "regime":
            groups = sorted({g for v in d.values() for g in v})
            L += ["| arm | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
            for a, v in d.items():
                L.append(f"| {a} | " + " | ".join(f"{v[g].pct()} (n={v[g].n})" for g in groups) + " |")
            continue
        c1, c2 = SPLIT_COLS.get(name, ("share of pairs", "follows, near-ties counted as misses"))
        L += [f"| arm | {c1} | {c2} |", "|---|---|---|"]
        for a, (x, y) in d.items():
            first = f"{100 * x:.1f}%" if isinstance(x, float) else f"{x.pct()}" + (f" (n={x.n})" if x.n else "")
            L.append(f"| {a} | {first} | {y.pct()}" + (f" (n={y.n})" if y.n else "") + " |")
    return "\n".join(L) + "\n"


def to_json(out: dict) -> str:
    return json.dumps(out, indent=1, default=lambda o: o.__dict__ if isinstance(o, Stat) else None) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--exp", default="9a")
    p.add_argument("--layer", type=int, default=20)
    p.add_argument("--subset", choices=("report", "selection", "all"), default="report",
                   help="which half of the prompts to score (Alan's data: the report half; a fresh bank: all)")
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    p.add_argument("--comparators", nargs="+", default=list(DEFAULT_COMPARATORS))
    p.add_argument("--y0-arm", default=None)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--g3-layer", type=int, default=13, help="layer of the all-token donor patch for gate G3")
    p.add_argument("--drop-pairs", nargs="+", default=[], help="pair ids to leave out (robustness card)")
    p.add_argument("--drop-shared", nargs=2, type=Path, metavar=("TEST_BANK", "OTHER_BANK"),
                   help="leave out the test bank's pairs whose (horizon, far delay) occurs in the other bank")
    p.add_argument("--out", type=Path, default=None, help="write <out>.md and <out>.json")
    a = p.parse_args(argv)
    drop = list(a.drop_pairs) + (shared_pairs(*a.drop_shared) if a.drop_shared else [])
    run = Run(a.run, a.exp, a.layer, a.y0_arm, a.subset, drop)
    res = score(run, a.arms, a.comparators, a.B, a.seed, a.margin, g3_layer=a.g3_layer)
    md = to_markdown(res)
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.with_suffix(".md").write_text(md)
        a.out.with_suffix(".json").write_text(to_json(res))


if __name__ == "__main__":
    main()
