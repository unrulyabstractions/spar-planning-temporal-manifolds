"""Phase 0 of trace_reread (SPEC.md): which horizon the saved thinking traces of rounds 1-3 write, against the prompt's,
the patch source's and the answer. CPU only, no model.

Per trace (every arm, the noop included): the rung of every mention of the stated horizon's number inside the thinking
(trace_edit.written_rungs: "N years" is the prompt's rung, "N decades" the +1 source, "N months" the -1 source), and
the old names_source flag (the stated source string only) against the fixed one (hyphen and singular forms too).
Per patch arm and sign: how often the trace writes the source, first / last / only, and the answer's shift against
the noop (dy) on items whose last restatement is the source vs the prompt's own horizon, with an item bootstrap.

Usage: ~/miniconda3/envs/mp/bin/python phase0.py [--out phase0.json]   (run from this directory)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "evaluation"), str(HERE.parents[2] / "steering"), str(HERE.parents[2] / "prompt_bank")]
import trace_edit as te  # noqa: E402

RESULTS = Path("/home/Jared/SPAR/results")
T0_BANK = HERE.parents[2] / "prompt_bank/data/t0_s0/prompts.jsonl"
# (round, gencheck dir, bank) for every set of thinking-on traces with an explicit "N unit" horizon
SETS = [("r1", RESULTS / "th/think/on/L16_k4_o0", T0_BANK), ("r1", RESULTS / "th/think/on/L8_k4_o0", T0_BANK),
        ("r1", RESULTS / "th/think/on/L24_k4_o0", T0_BANK),
        ("r1", RESULTS / "th/think/on/L32_k4_o0", T0_BANK), ("r1", RESULTS / "th/think/on/L16_k4_o1", T0_BANK),
        ("r2", RESULTS / "t2/think2/M", T0_BANK), ("r2", RESULTS / "t2/think2/W0.25", T0_BANK),
        ("r2", RESULTS / "t2/think2/W0.5", T0_BANK), ("r2", RESULTS / "t2/think2/E64", T0_BANK),
        ("r2", RESULTS / "t2/think2/E256", T0_BANK),
        ("r3", RESULTS / "t3/think3/R", T0_BANK), ("r3", RESULTS / "t3/think3/L8", T0_BANK),
        ("r3", RESULTS / "t3/think3/L24", T0_BANK), ("r3", RESULTS / "t3/think3/N", T0_BANK)] + [
        ("r3", RESULTS / f"t3/think3/et/{t}", RESULTS / f"t3/think3/banks/{t}/prompts.jsonl")
        for t in ("city_values", "public_health", "coding_agent")]
STEP = {"+": 1, "-": -1}


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def boot_mean(v, B=2000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 3:
        return float(v.mean()) if len(v) else None, None
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def old_names(think, horizon):
    return re.search(rf"(?<![\d.,]){re.escape(horizon)}", think) is not None


def rung_of(horizon, steps):
    return te.SINGULAR[te.stepped_unit(horizon.split(" ", 1)[1], steps).lower()]


def describe_set(rnd, d, bank_path):
    bank = {r["uid"]: r for r in read_jsonl(bank_path)}
    g = d / "gencheck"
    noop = {r["uid"]: r for r in read_jsonl(g / "none.jsonl")}
    out = []
    for f in sorted(g.glob("*.jsonl")):
        arm = f.stem
        if not (g / "traces" / f"{arm}.s0.jsonl").exists():     # round 1 kept the shared noop's traces once
            continue
        rows = {r["uid"]: r for r in read_jsonl(f)}
        traces = {t["uid"]: t for t in read_jsonl(g / "traces" / f"{arm}.s0.jsonl")}
        sign = arm[-1] if arm[-1] in "+-" and arm != "none" else None
        per = []
        for uid, r in rows.items():
            h = bank[uid]["horizon"]
            text = traces[uid]["text"]
            think = text[:te.think_end(text)]
            rungs = te.written_rungs(text, h)
            own = te.SINGULAR[h.split(" ", 1)[1].lower()]
            src = rung_of(h, STEP[sign]) if sign else None
            n0 = noop.get(uid, {})
            per.append({
                "uid": uid, "y": r["y"], "forced": r["forced"], "chose_far": r["chose_far"],
                "n_mentions": len(rungs), "n_own": rungs.count(own), "n_src": rungs.count(src) if src else 0,
                "first": rungs[0] if rungs else None, "last": rungs[-1] if rungs else None,
                "own": own, "src": src,
                "names_source_old": old_names(think, te.stepped_unit(h.split(" ", 1)[1], STEP[sign]).join(
                    [h.split(" ", 1)[0] + " ", ""])) if sign else None,
                "dy": (r["y"] - n0["y"]) if (r["y"] is not None and n0.get("y") is not None) else None,
                "natural_pair": (not r["forced"]) and not n0.get("forced", True)})
        out.append({"round": rnd, "dir": str(d.relative_to(RESULTS)), "arm": arm, "sign": sign, "rows": per})
    return out


def summarise(entry):
    rows = [r for r in entry["rows"] if r["y"] is not None]
    s = {"round": entry["round"], "dir": entry["dir"], "arm": entry["arm"], "n": len(rows),
         "mentions_per_trace": float(np.mean([r["n_mentions"] for r in rows])),
         "own_any": float(np.mean([r["n_own"] > 0 for r in rows])),
         "forced": float(np.mean([r["forced"] for r in rows]))}
    if entry["sign"]:
        s.update({
            "src_any": float(np.mean([r["n_src"] > 0 for r in rows])),
            "src_only": float(np.mean([r["n_src"] > 0 and r["n_own"] == 0 for r in rows])),
            "both": float(np.mean([r["n_src"] > 0 and r["n_own"] > 0 for r in rows])),
            "last_src": float(np.mean([r["last"] == r["src"] for r in rows])),
            "first_src": float(np.mean([r["first"] == r["src"] for r in rows])),
            "names_source_old": float(np.mean([bool(r["names_source_old"]) for r in rows]))})
        # the answer's shift against the noop by what the last restatement says, natural pairs only
        for tag, keep in (("last_src", lambda r: r["last"] == r["src"]), ("last_own", lambda r: r["last"] == r["own"])):
            dy = [r["dy"] for r in rows if r["dy"] is not None and r["natural_pair"] and keep(r)]
            m, ci = boot_mean(dy)
            s[f"dy_{tag}"] = {"n": len(dy), "mean": m, "ci": ci}
    return s


def pooled_written_vs_prompt(entries):
    """Patch arms only, natural pairs: dy regressed on whether the last restatement is the source, with one fixed
    effect per arm and sign (the prompt-side patch), so the coefficient compares traces under the same patch."""
    X, y, groups = [], [], []
    for e in entries:
        if not e["sign"] or not e["arm"].startswith("patch") or "null" in e["arm"]:
            continue
        for r in e["rows"]:
            if r["dy"] is None or not r["natural_pair"] or r["last"] not in (r["src"], r["own"]):
                continue
            X.append(1.0 if r["last"] == r["src"] else 0.0)
            y.append(r["dy"] * (1 if e["sign"] == "+" else -1))     # signed toward the source
            groups.append(f"{e['dir']}|{e['arm']}")
    X, y = np.array(X), np.array(y)
    names = sorted(set(groups))
    G = np.array([[g == n for n in names] for g in groups], float)

    def coef(idx):
        A = np.column_stack([X[idx], G[idx]])
        return float(np.linalg.lstsq(A, y[idx], rcond=None)[0][0])

    rng = np.random.default_rng(0)
    boots = [coef(rng.integers(0, len(y), len(y))) for _ in range(2000)]
    within = [g for g in names if 0 < X[[k for k, gg in enumerate(groups) if gg == g]].mean() < 1]
    return {"n": len(y), "n_groups": len(names), "groups_with_both": within, "coef_signed_dy_src_vs_own": coef(
        np.arange(len(y))), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "phase0.json"))
    a = ap.parse_args()
    entries = [e for rnd, d, b in SETS for e in describe_set(rnd, d, b)]
    table = [summarise(e) for e in entries]
    res = {"arms": table, "pooled": pooled_written_vs_prompt(entries)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("| dir | arm | n | mentions/trace | own any | src any | src only | both | first src | last src | "
          "old names_source | forced | dy last=src (n) | dy last=own (n) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    f = lambda v: "" if v is None else f"{v:.2f}"                       # noqa: E731
    for s in table:
        if s["arm"] != "none" and not s["arm"].startswith("patch"):
            continue
        dy = lambda k: (f"{s[k]['mean']:+.2f} ({s[k]['n']})" if s.get(k) and s[k]["mean"] is not None else "")  # noqa
        print(f"| {s['dir']} | {s['arm']} | {s['n']} | {s['mentions_per_trace']:.1f} | {f(s['own_any'])} | "
              f"{f(s.get('src_any'))} | {f(s.get('src_only'))} | {f(s.get('both'))} | {f(s.get('first_src'))} | "
              f"{f(s.get('last_src'))} | {f(s.get('names_source_old'))} | {f(s['forced'])} | {dy('dy_last_src')} | "
              f"{dy('dy_last_own')} |")
    print("pooled:", json.dumps(res["pooled"]))


if __name__ == "__main__":
    main()
