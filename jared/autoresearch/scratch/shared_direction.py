"""Round 5 (SPEC_think_steer5.md): push along one horizon direction learned on numbers, at the phrase's last token.

  fit     (local) the trend direction: the covariance of the L16 state at the unit token with log10 years, over T0's
          extraction prompts (round 4's states.npz, group "fit"), unit-normalized. Prints how it orders the held-out
          explicit horizons, the life-event rungs and the vague rungs, and the size of an explicit unit step along it.
  bundle  (box) a steer-method/1 push bundle "trend" holding that direction, at the CAA bundle's layer, site and
          typical_norm, so x means the same for it and for the covariance-matched random directions.
  gate    (box) the push strength that beats its nulls on explicit horizons: the largest x whose trend odd y has a
          95% pair-bootstrap CI above 0 and exceeds every null's |odd y| at that x; prints it, or "none".

Usage: shared_direction.py fit STATES.npz --out DIR.npz
       shared_direction.py bundle DIR.npz --ref CAA_BUNDLE --out BUNDLE_DIR
       shared_direction.py gate X=OUT_DIR [X=OUT_DIR ...] --nulls covariance[0] covariance[1] [--span horizon_last]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

LAYER, SITE = 16, "horizon_last"


def trend_direction(H: np.ndarray, years: np.ndarray) -> np.ndarray:
    """The covariance of each state dimension with log10 years, unit-normalized: the pattern of a horizon decoder
    (steer.methods' "trend", without its regime demeaning: these prompts are all near_only or both)."""
    w = (H - H.mean(0)).T @ (years - years.mean())
    return w / np.linalg.norm(w)


def cmd_fit(a) -> None:
    z = np.load(a.states)
    meta = json.loads(str(z["meta"]))
    H = z[f"phrase_L{LAYER}"].astype(np.float64)
    group = np.array([m["group"] for m in meta])
    years = np.array([m.get("log10_years", np.nan) for m in meta], dtype=float)
    fit = group == "fit"
    u = trend_direction(H[fit], years[fit])
    slope = np.polyfit(H[fit] @ u, years[fit], 1)[0]
    held = group == "explicit"
    print(f"trend: {fit.sum()} fit prompts; {slope:.4f} decades per unit of norm; held-out explicit Spearman "
          f"{spearmanr(H[held] @ u, years[held])[0]:.2f}")
    for g in ("implied", "vague", "open"):
        rows = [(m["rung"], m["phrase"], h @ u) for m, h in zip(meta, H) if m["group"] == g]
        means = {r: (ph, np.mean([p for rr, _, p in rows if rr == r])) for r, ph, _ in rows}
        print(f"  {g}: rung order Spearman {spearmanr(sorted(means), [means[r][1] for r in sorted(means)])[0]:.2f}; "
              + "; ".join(f"{ph[-24:]} {p * slope:+.2f}" for _, (ph, p) in sorted(means.items())))
    np.savez(a.out, direction=u, slope=slope, layer=LAYER, site=SITE,
             uids=np.array([m["uid"] for m, f in zip(meta, fit) if f]))
    print(f"wrote {a.out}")


def cmd_bundle(a) -> None:
    from steer.activations import file_sha256          # PYTHONPATH: steering and prompt_bank
    ref = json.loads((Path(a.ref) / "method.json").read_text())
    d = np.load(a.direction)
    if (int(d["layer"]), str(d["site"])) != (ref["layer"], ref["site"]):
        sys.exit(f"the direction is at L{d['layer']} {d['site']}, the reference bundle at L{ref['layer']} {ref['site']}")
    norm = float(ref["request"]["typical_norm"])
    out = Path(a.out)
    out.mkdir(parents=True)
    np.savez(out / "arrays.npz", direction=d["direction"], typical_norm=norm)
    (out / "fit.json").write_text(json.dumps({"diagnostics": {"typical_norm": norm}}))
    (out / "fit_uids.jsonl").write_text("".join(json.dumps({"uid": str(u)}) + "\n" for u in d["uids"]))
    (out / "search.jsonl").write_text("")
    files = ("arrays.npz", "fit.json", "fit_uids.jsonl", "search.jsonl")
    meta = {"format": "steer-method/1", "method_id": out.name, "method": "trend", "kind": "push", "layer": ref["layer"],
            "site": ref["site"], "default_positions": ref["default_positions"],
            "request": {"name": "strength", "unit": "fraction of typical_norm (the CAA bundle's)",
                        "sign": "+x moves toward longer horizons", "typical_norm": norm},
            "notes": "shared_direction.py: covariance with log10 years over T0's extraction prompts (round 4 states)",
            "files": {n: file_sha256(out / n) for n in files}}
    (out / "method.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} (typical_norm {norm:.1f}, from {a.ref})")


def odd_y(out_dir: Path, label: str) -> dict:
    """{uid: (y+ - y-)/2} for an arm's two gencheck files."""
    ys = {}
    for sign in "+-":
        for line in open(out_dir / "gencheck" / f"{label}{sign}.jsonl"):
            r = json.loads(line)
            if r["y"] is not None:
                ys.setdefault(r["uid"], {})[sign] = r["y"]
    return {u: (v["+"] - v["-"]) / 2 for u, v in ys.items() if len(v) == 2}


def pair_ci(odd: dict, boot: int = 2000) -> tuple[float, float]:
    pairs = {}
    for u, v in odd.items():
        pairs.setdefault(u.split("-")[0], []).append(v)
    keys, rng = sorted(pairs), np.random.default_rng(0)
    means = [np.mean([v for k in rng.choice(keys, len(keys)) for v in pairs[k]]) for _ in range(boot)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def cmd_gate(a) -> None:
    passing = []
    for entry in a.runs:
        x, _, out_dir = entry.partition("=")
        trend = odd_y(Path(out_dir), f"trend@{a.span}")
        lo, hi = pair_ci(trend)
        nulls = [abs(np.mean(list(odd_y(Path(out_dir), f"{n}@{a.span}").values()))) for n in a.nulls]
        ok = lo > 0 and np.mean(list(trend.values())) > max(nulls)
        print(f"x {x}: trend odd y {np.mean(list(trend.values())):+.2f} [{lo:+.2f}, {hi:+.2f}], nulls |odd y| "
              + ", ".join(f"{n:.2f}" for n in nulls) + (" PASS" if ok else ""), file=sys.stderr)
        if ok:
            passing.append(float(x))
    print(max(passing) if passing else "none")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("states")
    f.add_argument("--out", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("direction")
    b.add_argument("--ref", required=True)
    b.add_argument("--out", required=True)
    g = sub.add_parser("gate")
    g.add_argument("runs", nargs="+")
    g.add_argument("--nulls", nargs="+", required=True)
    g.add_argument("--span", default=SITE)
    a = p.parse_args()
    {"fit": cmd_fit, "bundle": cmd_bundle, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
