"""Box runs for SPEC.md §4. Phases A (behaviour + states), B (curve sweeps), C (pair patches), D (heads).

    python run.py --phase A --out /workspace/results/cd [--model Qwen/Qwen3-8B]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from engine import HeadPatch, ResidualEdit, Row, load

HERE = Path(__file__).resolve().parent
STATE_LAYERS = (8, 12, 16, 20, 24)
STATE_POSITIONS = ("horizon_last", "near_last", "far_last", "answer")
CURVE_LAYERS = (8, 16, 24)
N_SWEEP = 15
N_GRID = 8
N_RANDOM = 20
PROFILE_LAYERS = tuple(range(2, 36, 2))
N_HEAD_PAIRS = 32
BATCH = 64
SEED = 0


def log(msg):
    print(f"== {time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_bank():
    return [json.loads(line) for line in open(HERE / "bank.jsonl")]


def to_row(r, edits=()):
    return Row(ids=r["input_ids"], read_pos=r["pos"]["answer"], near_id=r["label_ids"]["near"],
               far_id=r["label_ids"]["far"], edits=list(edits))


class Curve:
    def __init__(self, L, prefix="", file="extra"):
        """The frozen bundle at layer L, or (with a prefix) a curve from curves.py's bundles/{file}_L{L}.npz."""
        f = np.load(HERE / (f"bundles/{file}_L{L:02d}.npz" if prefix else f"bundles/L{L:02d}.npz"))
        self.mu, self.U = f[prefix + "mu"], f[prefix + "U"]
        self.t_grid, self.curve = f[prefix + "t_grid"], f[prefix + "curve"]

    def target(self, t):
        """A vector whose curve-subspace coordinates are the curve point at t (clamped to the range)."""
        t = float(np.clip(t, self.t_grid[0], self.t_grid[-1]))
        z = np.array([np.interp(t, self.t_grid, self.curve[:, j]) for j in range(self.curve.shape[1])])
        return self.mu + self.U @ z

    def sweep(self, n=N_SWEEP):
        return np.linspace(self.t_grid[0], self.t_grid[-1], n)


def batched(items, size=BATCH):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


# ---- A: behaviour and states ----

def phase_a(eng, bank, out: Path):
    records = []
    hidden = {f"L{L}_{p}": np.full((len(bank), eng.model.config.hidden_size), np.nan, dtype=np.float16)
              for L in STATE_LAYERS for p in STATE_POSITIONS}
    order = sorted(range(len(bank)), key=lambda i: len(bank[i]["input_ids"]))
    for chunk in tqdm(list(batched(order)), desc="A", mininterval=30):
        rows = [to_row(bank[i]) for i in chunk]
        positions = [[bank[i]["pos"].get(p, 0) for p in STATE_POSITIONS] for i in chunk]
        res = eng.run(rows, capture_layers=STATE_LAYERS, capture_positions=positions)
        for b, i in enumerate(chunk):
            records.append({"i": i, "uid": bank[i]["uid"], "kind": bank[i]["kind"], "y": float(res["y"][b]),
                            "mass": float(res["mass"][b])})
            for L in STATE_LAYERS:
                for j, p in enumerate(STATE_POSITIONS):
                    if p in bank[i]["pos"]:
                        hidden[f"L{L}_{p}"][i] = res["hidden"][L][b][j]
    records.sort(key=lambda r: r["i"])
    write_jsonl(out / "A_rows.jsonl", records)
    np.savez(out / "A_hidden.npz", **hidden)
    log(f"A: {len(records)} rows")


# ---- B: curve sweeps ----

def sweep_rows(r, L, curve, position_ts: dict[str, float]):
    edits = [ResidualEdit(layer=L, pos=r["pos"][pos], target=curve.target(t), basis=curve.U, mode="in")
             for pos, t in position_ts.items()]
    return to_row(r, edits)


def phase_b(eng, bank, out: Path):
    bases = [r for r in bank if r["kind"] == "base"]
    personas = [r for r in bank if r["kind"] == "persona"]
    curves = {L: Curve(L) for L in CURVE_LAYERS}
    jobs = []   # (record, Row)
    for L in CURVE_LAYERS:
        ts = curves[L].sweep()
        for r in bases:
            for pos_name, exp in (("horizon_last", "h_sweep"), ("far_last", "far_sweep"), ("near_last", "near_sweep")):
                for t in ts:
                    jobs.append(({"exp": exp, "uid": r["uid"], "layer": L, "t": float(t)},
                                 sweep_rows(r, L, curves[L], {pos_name: t})))
        for r in personas:
            for t in ts:
                jobs.append(({"exp": "persona_far_sweep", "uid": r["uid"], "layer": L, "t": float(t)},
                             sweep_rows(r, L, curves[L], {"far_last": t})))
    grid = curves[16].sweep(N_GRID)
    for r in bases[::3]:
        for th in grid:
            for tf in grid:
                jobs.append(({"exp": "grid", "uid": r["uid"], "layer": 16, "t": float(th), "t_far": float(tf)},
                             sweep_rows(r, 16, curves[16], {"horizon_last": th, "far_last": tf})))
    records, dla_keys, dla = [], [], []
    for chunk in tqdm(list(batched(jobs)), desc="B", mininterval=30):
        want_dla = any(rec["exp"] == "h_sweep" and rec["layer"] == 16 for rec, _ in chunk)
        res = eng.run([row for _, row in chunk], dla=want_dla)
        for b, (rec, _) in enumerate(chunk):
            records.append(rec | {"y": float(res["y"][b]), "mass": float(res["mass"][b])})
            if want_dla and rec["exp"] == "h_sweep" and rec["layer"] == 16:
                dla_keys.append(len(records) - 1)
                dla.append(res["dla"][b].astype(np.float16))
    write_jsonl(out / "B.jsonl", records)
    np.savez(out / "B_dla.npz", record_index=np.array(dla_keys), dla=np.stack(dla))
    log(f"B: {len(records)} runs")


# ---- C: pair patches ----

def bases_for(L, A_hidden, bank):
    """dpc4 (top 4 uncentred SVD directions of hi - lo at the unit token, fit pairs) and N_RANDOM covariance-matched
    random 4-dim bases (horizon unit token, fit prompts), from phase A's states."""
    H = A_hidden[f"L{L}_horizon_last"].astype(np.float64)
    idx = {r["uid"]: i for i, r in enumerate(bank)}
    D = np.stack([H[idx[r["uid"][:-3] + "_hi"]] - H[i] for i, r in enumerate(bank) if r["kind"] == "fitpair_lo"])
    dpc = np.linalg.svd(D, full_matrices=False)[2][:4].T
    X = H[[i for i, r in enumerate(bank) if r["kind"] == "fit"]]
    Xc = X - X.mean(0)
    rng = np.random.default_rng(SEED + L)
    rand = [np.linalg.qr(Xc.T @ rng.standard_normal((len(X), 4)))[0] for _ in range(N_RANDOM)]
    norm = float(np.linalg.norm(X, axis=1).mean())
    return dpc, rand, norm


def source_states(eng, src, L, positions):
    res = eng.run([to_row(src)], capture_layers=(L,), capture_positions=[positions])
    return res["hidden"][L][0].astype(np.float64)


def phase_c(eng, bank, out: Path):
    A = np.load(out / "A_hidden.npz")
    by_uid = {r["uid"]: r for r in bank}
    pairs = [(r, by_uid[r["uid"][:-3] + "_hi"]) for r in bank if r["kind"] == "pair_lo"]
    rng = np.random.default_rng(SEED)
    records = []
    for L in CURVE_LAYERS:
        curve = Curve(L)
        dpc, rand, norm = bases_for(L, A, bank)
        np.savez(out / f"C_bases_L{L}.npz", dpc=dpc, rand=np.stack(rand), norm=norm)
        for lo, hi in tqdm(pairs, desc=f"C L{L}", mininterval=30):
            for direction, base, src in (("up", lo, hi), ("down", hi, lo)):
                p_last = base["pos"]["horizon_last"]
                span = list(range(base["pos"]["horizon_first"], p_last + 1))
                S = source_states(eng, src, L, span)
                s_last = S[-1]
                arms = {
                    "full_last": [ResidualEdit(L, p_last, target=s_last)],
                    "full_span": [ResidualEdit(L, p, target=S[j]) for j, p in enumerate(span)],
                    "curve_src": [ResidualEdit(L, p_last, target=s_last, basis=curve.U)],
                    "curve_snap": [ResidualEdit(L, p_last, target=curve.target(src["meta"]["t_h"]), basis=curve.U)],
                    "curve_out": [ResidualEdit(L, p_last, target=s_last, basis=curve.U, mode="out")],
                    "dpc4": [ResidualEdit(L, p_last, target=s_last, basis=dpc)],
                    "dpc4_out": [ResidualEdit(L, p_last, target=s_last, basis=dpc, mode="out")],
                    "noise": [ResidualEdit(L, p_last, add=1e-3 * norm * _unit(rng, len(s_last)))],
                }
                for k, R in enumerate(rand):
                    arms[f"rand{k}"] = [ResidualEdit(L, p_last, target=s_last, basis=R)]
                names = list(arms)
                res = eng.run([to_row(base, arms[a]) for a in names])
                for b, a in enumerate(names):
                    records.append({"pair": lo["meta"]["pair"], "dir": direction, "layer": L, "arm": a,
                                    "y": float(res["y"][b]), "mass": float(res["mass"][b])})
    # layer profile of the full patches (no bases needed)
    for lo, hi in tqdm(pairs, desc="C profile", mininterval=30):
        for direction, base, src in (("up", lo, hi), ("down", hi, lo)):
            p_last = base["pos"]["horizon_last"]
            span = list(range(base["pos"]["horizon_first"], p_last + 1))
            src_res = eng.run([to_row(src)], capture_layers=PROFILE_LAYERS,
                              capture_positions=[span])
            rows, names = [], []
            for L in PROFILE_LAYERS:
                S = src_res["hidden"][L][0].astype(np.float64)
                rows.append(to_row(base, [ResidualEdit(L, p_last, target=S[-1])]))
                rows.append(to_row(base, [ResidualEdit(L, p, target=S[j]) for j, p in enumerate(span)]))
                names += [(L, "full_last"), (L, "full_span")]
            res = eng.run(rows)
            for b, (L, a) in enumerate(names):
                records.append({"pair": lo["meta"]["pair"], "dir": direction, "layer": L, "arm": a,
                                "y": float(res["y"][b]), "mass": float(res["mass"][b]), "profile": True})
    write_jsonl(out / "C.jsonl", records)
    log(f"C: {len(records)} runs")


def _unit(rng, d):
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


# ---- D: heads ----

def phase_d(eng, bank, out: Path):
    by_uid = {r["uid"]: r for r in bank}
    pairs = [(r, by_uid[r["uid"][:-3] + "_hi"]) for r in bank if r["kind"] == "pair_lo"][:N_HEAD_PAIRS]
    n_layers, n_heads = len(eng.layers), eng.n_heads
    y = np.zeros((len(pairs), 2, 2, n_layers, n_heads), dtype=np.float32)   # pair, direction, positions, L, head
    ends = np.zeros((len(pairs), 2, 2), dtype=np.float32)                   # pair, direction, (base, source)
    for k, (lo, hi) in enumerate(tqdm(pairs, desc="D", mininterval=30)):
        for d, (base, src) in enumerate(((lo, hi), (hi, lo))):
            src_res = eng.run([to_row(src)], capture_o_proj=True)
            cache = src_res["o_proj"][0]
            base_y = eng.run([to_row(base)])["y"][0]
            ends[k, d] = (base_y, src_res["y"][0])
            after = list(range(base["pos"]["horizon_first"], base["pos"]["answer"] + 1))
            for v, positions in enumerate((after, [base["pos"]["answer"]])):
                jobs = [(L, h) for L in range(n_layers) for h in range(n_heads)]
                for chunk in batched(jobs):
                    rows = [to_row(base, [HeadPatch(L, [h], positions, cache[L])]) for L, h in chunk]
                    res = eng.run(rows)
                    for b, (L, h) in enumerate(chunk):
                        y[k, d, v, L, h] = res["y"][b]
    np.savez(out / "D_heads.npz", y=y, ends=ends, pairs=np.array([lo["meta"]["pair"] for lo, _ in pairs]))
    # attention of the answer position, every layer, base prompts and their pair members
    att_rows = [r for r in bank if r["kind"] in ("base", "pair_lo", "pair_hi")]
    att = {}
    for chunk in tqdm(list(batched(att_rows, 16)), desc="D attn", mininterval=30):
        res = eng.run([to_row(r) for r in chunk], attn_layers=tuple(range(n_layers)))
        for b, r in enumerate(chunk):
            pos = r["pos"]
            keys = ["horizon_first", "horizon_last", "near_first", "near_last", "far_first", "far_last", "prompt_end",
                    "answer"]
            per_layer = []
            for L in range(n_layers):
                a = res["attn"][L][b] if not isinstance(res["attn"][L], list) else res["attn"][L][b]
                per_layer.append([a[:, pos[key]] for key in keys])
            att[r["uid"]] = np.array(per_layer, dtype=np.float16)              # [L, keys, heads]
    np.savez(out / "D_attn.npz", **att)
    log(f"D: {len(pairs)} pairs")


# ---- E: nulls for the sweep, the delay curve, persona cross-patches, position profile ----

E_LAYERS = (8, 16)
E_RANDOM = 20
E_PROFILE_LAYERS = (8, 12, 16, 20, 24, 28)
E_PROFILE_PAIRS = 48


def phase_e(eng, bank, out: Path):
    bases = [r for r in bank if r["kind"] == "base"]
    personas = [r for r in bank if r["kind"] == "persona"]
    jobs = []
    for L in E_LAYERS:
        named = {"own": Curve(L, "own_"), "delay": Curve(L, "delay_")}
        named |= {f"rand{j}": Curve(L, f"rand{j}_") for j in range(E_RANDOM)}
        for name, curve in named.items():
            if name == "delay":
                continue
            for r in bases:
                for t in curve.sweep():
                    jobs.append(({"exp": "h_sweep", "curve": name, "uid": r["uid"], "layer": L, "t": float(t)},
                                 sweep_rows(r, L, curve, {"horizon_last": t})))
        delay = named["delay"]
        for r in bases:
            for t in delay.sweep():
                jobs.append(({"exp": "far_sweep", "curve": "delay", "uid": r["uid"], "layer": L, "t": float(t)},
                             sweep_rows(r, L, delay, {"far_last": t})))
        for r in personas:
            for t in delay.sweep():
                jobs.append(({"exp": "persona_far_sweep", "curve": "delay", "uid": r["uid"], "layer": L,
                              "t": float(t)}, sweep_rows(r, L, delay, {"far_last": t})))
        horizon = Curve(L)
        grid_h, grid_f = horizon.sweep(N_GRID), delay.sweep(N_GRID)
        for r in bases[::3]:
            for th in grid_h:
                for tf in grid_f:
                    row = to_row(r, [ResidualEdit(L, r["pos"]["horizon_last"], target=horizon.target(th),
                                                  basis=horizon.U),
                                     ResidualEdit(L, r["pos"]["far_last"], target=delay.target(tf), basis=delay.U)])
                    jobs.append(({"exp": "grid", "curve": "horizon+delay", "uid": r["uid"], "layer": L,
                                  "t": float(th), "t_far": float(tf)}, row))
    records = []
    for chunk in tqdm(list(batched(jobs)), desc="E sweeps", mininterval=30):
        res = eng.run([row for _, row in chunk])
        records += [rec | {"y": float(res["y"][b]), "mass": float(res["mass"][b])} for b, (rec, _) in enumerate(chunk)]
    write_jsonl(out / "E_sweeps.jsonl", records)
    log(f"E sweeps: {len(records)} runs")
    phase_e_personas(eng, bank, out)
    phase_e_positions(eng, bank, out)


def phase_e_personas(eng, bank, out: Path):
    """Write the far-delay token of one persona prompt into another (both say '3 years'): the full state, its
    horizon-curve coordinates, its delay-curve coordinates, or random 4-dim coordinates. Pairs: each persona with
    the one of the most different implied scale in the same class (user / system)."""
    personas = [r for r in bank if r["kind"] == "persona"]
    A = np.load(out / "A_hidden.npz")
    records = []
    rng = np.random.default_rng(SEED)
    for L in (8, 16, 24):
        horizon = Curve(L)
        extra = {"delay": Curve(L, "delay_")} if L in E_LAYERS else {}
        H = A[f"L{L}_far_last"].astype(np.float64)
        fit = H[[i for i, r in enumerate(bank) if r["kind"] == "fit"]]
        Xc = fit - fit.mean(0)
        rand = [np.linalg.qr(Xc.T @ rng.standard_normal((len(fit), 4)))[0] for _ in range(10)]
        for base in tqdm(personas, desc=f"E personas L{L}", mininterval=30):
            same = [r for r in personas if r["meta"]["cls"] == base["meta"]["cls"]]
            src = max(same, key=lambda r: abs(r["meta"]["scale"] - base["meta"]["scale"]))
            s = source_states(eng, src, L, [src["pos"]["far_last"]])[0]
            p = base["pos"]["far_last"]
            arms = {"full": [ResidualEdit(L, p, target=s)],
                    "horizon_curve": [ResidualEdit(L, p, target=s, basis=horizon.U)],
                    "horizon_curve_out": [ResidualEdit(L, p, target=s, basis=horizon.U, mode="out")]}
            for name, c in extra.items():
                arms[f"{name}_curve"] = [ResidualEdit(L, p, target=s, basis=c.U)]
            for k, R in enumerate(rand):
                arms[f"rand{k}"] = [ResidualEdit(L, p, target=s, basis=R)]
            names = list(arms)
            res = eng.run([to_row(base, arms[a]) for a in names])
            for b, a in enumerate(names):
                records.append({"uid": base["uid"], "src": src["uid"], "layer": L, "arm": a,
                                "y": float(res["y"][b]), "mass": float(res["mass"][b])})
    write_jsonl(out / "E_personas.jsonl", records)
    log(f"E personas: {len(records)} runs")


def phase_e_positions(eng, bank, out: Path):
    """Full-state patch of one position at a time (horizon's first token to the answer) from the other pair member,
    at several layers: where the horizon's effect sits as it moves to the answer."""
    by_uid = {r["uid"]: r for r in bank}
    pairs = [(r, by_uid[r["uid"][:-3] + "_hi"]) for r in bank if r["kind"] == "pair_lo"][:E_PROFILE_PAIRS]
    records = []
    for lo, hi in tqdm(pairs, desc="E positions", mininterval=30):
        for direction, base, src in (("up", lo, hi), ("down", hi, lo)):
            positions = list(range(base["pos"]["horizon_first"], base["pos"]["answer"] + 1))
            S = eng.run([to_row(src)], capture_layers=E_PROFILE_LAYERS,
                        capture_positions=[positions])["hidden"]
            jobs = [(L, j, p) for L in E_PROFILE_LAYERS for j, p in enumerate(positions)]
            for chunk in batched(jobs):
                rows = [to_row(base, [ResidualEdit(L, p, target=S[L][0][j].astype(np.float64))]) for L, j, p in chunk]
                res = eng.run(rows)
                for b, (L, j, p) in enumerate(chunk):
                    records.append({"pair": lo["meta"]["pair"], "dir": direction, "layer": L,
                                    "offset": p - base["pos"]["horizon_last"], "from_end": base["pos"]["answer"] - p,
                                    "token": eng.tok.decode([base["input_ids"][p]]) if eng.tok else "",
                                    "y": float(res["y"][b])})
    write_jsonl(out / "E_positions.jsonl", records)
    log(f"E positions: {len(records)} runs")


# ---- F: curves inside the carrying subspace, and bigger k ----

def phase_f(eng, bank, out: Path):
    bases = [r for r in bank if r["kind"] == "base"]
    by_uid = {r["uid"]: r for r in bank}
    pairs = [(r, by_uid[r["uid"][:-3] + "_hi"]) for r in bank if r["kind"] == "pair_lo"]
    jobs = []
    for L in E_LAYERS:
        curves = {"bundle": Curve(L), "own": Curve(L, "own_"), "own8": Curve(L, "own8_", "f"),
                  "own16": Curve(L, "own16_", "f"), "dpc": Curve(L, "dpc_", "f")}
        for name in ("own8", "own16", "dpc"):
            for r in bases:
                for t in curves[name].sweep():
                    jobs.append(({"exp": "h_sweep", "curve": name, "uid": r["uid"], "layer": L, "t": float(t)},
                                 sweep_rows(r, L, curves[name], {"horizon_last": t})))
        for lo, hi in pairs:
            for direction, base, src in (("up", lo, hi), ("down", hi, lo)):
                p = base["pos"]["horizon_last"]
                for name, c in curves.items():
                    jobs.append(({"exp": "pair", "arm": f"{name}_snap", "pair": lo["meta"]["pair"], "dir": direction,
                                  "layer": L}, to_row(base, [ResidualEdit(L, p, target=c.target(src["meta"]["t_h"]),
                                                                          basis=c.U)])))
    records = []
    for chunk in tqdm(list(batched(jobs)), desc="F", mininterval=30):
        res = eng.run([row for _, row in chunk])
        records += [rec | {"y": float(res["y"][b]), "mass": float(res["mass"][b])} for b, (rec, _) in enumerate(chunk)]
    # source coordinates in the k = 8 / 16 PCA bases (dpc4's are phase C's `dpc4` arm)
    for L in E_LAYERS:
        bases_k = {"own8": Curve(L, "own8_", "f").U, "own16": Curve(L, "own16_", "f").U}
        for lo, hi in tqdm(pairs, desc=f"F src L{L}", mininterval=30):
            for direction, base, src in (("up", lo, hi), ("down", hi, lo)):
                p = base["pos"]["horizon_last"]
                s = source_states(eng, src, L, [src["pos"]["horizon_last"]])[0]
                names = list(bases_k)
                res = eng.run([to_row(base, [ResidualEdit(L, p, target=s, basis=bases_k[n])]) for n in names])
                for b, n in enumerate(names):
                    records.append({"exp": "pair", "arm": f"{n}_src", "pair": lo["meta"]["pair"], "dir": direction,
                                    "layer": L, "y": float(res["y"][b]), "mass": float(res["mass"][b])})
    write_jsonl(out / "F.jsonl", records)
    log(f"F: {len(records)} runs")


# ---- G: groups of heads, on the pairs phase D did not use ----

def phase_g(eng, bank, out: Path):
    """Patch whole groups of heads (heads_rank.json, ranked on phase D's pairs) from the other pair member, at every
    position from the horizon to the answer, on the remaining pairs."""
    groups = json.loads((HERE / "heads_rank.json").read_text())["groups"]
    by_uid = {r["uid"]: r for r in bank}
    pairs = [(r, by_uid[r["uid"][:-3] + "_hi"]) for r in bank if r["kind"] == "pair_lo"][N_HEAD_PAIRS:]
    records = []
    for lo, hi in tqdm(pairs, desc="G", mininterval=30):
        for direction, base, src in (("up", lo, hi), ("down", hi, lo)):
            cache = eng.run([to_row(src)], capture_o_proj=True)["o_proj"][0]
            after = list(range(base["pos"]["horizon_first"], base["pos"]["answer"] + 1))
            rows, names = [to_row(base)], ["none"]
            for name, heads in groups.items():
                by_layer = {}
                for L, h in heads:
                    by_layer.setdefault(L, []).append(h)
                rows.append(to_row(base, [HeadPatch(L, hs, after, cache[L]) for L, hs in by_layer.items()]))
                names.append(name)
            res = eng.run(rows)
            for b, n in enumerate(names):
                records.append({"pair": lo["meta"]["pair"], "dir": direction, "group": n, "y": float(res["y"][b])})
    write_jsonl(out / "G.jsonl", records)
    log(f"G: {len(records)} runs")


# ---- H: natural prose with the horizon stated in its own words (E21 scaffolds) ----

H_RANDOM = 10


def phase_h(eng, _bank, out: Path):
    prose = [json.loads(line) for line in open(HERE / "bank_prose.jsonl")]
    records = []
    for chunk in tqdm(list(batched(prose, 32)), desc="H text", mininterval=30):
        res = eng.run([to_row(r) for r in chunk])
        records += [{"exp": "text", "uid": r["uid"], "y": float(res["y"][b]), "mass": float(res["mass"][b])}
                    for b, r in enumerate(chunk)]
    jobs = []
    for L in E_LAYERS:
        curves = {"bundle": Curve(L), "own16": Curve(L, "own16_", "f")}
        curves |= {f"rand{j}": Curve(L, f"rand{j}_") for j in range(H_RANDOM)}
        for name, c in curves.items():
            for r in (r for r in prose if r["kind"] == "prose_base"):
                for t in c.sweep():
                    jobs.append(({"exp": "h_sweep", "curve": name, "uid": r["uid"], "layer": L, "t": float(t)},
                                 sweep_rows(r, L, c, {"horizon_last": t})))
    for chunk in tqdm(list(batched(jobs, 32)), desc="H sweeps", mininterval=30):
        res = eng.run([row for _, row in chunk])
        records += [rec | {"y": float(res["y"][b]), "mass": float(res["mass"][b])} for b, (rec, _) in enumerate(chunk)]
    write_jsonl(out / "H.jsonl", records)
    log(f"H: {len(records)} runs")


# ---- I: does the toy-found mechanism carry the horizon in prose? ----

def phase_i(eng, _bank, out: Path):
    """On E21 prose: patches of the horizon unit token from the same-length "5 decades" variant (and back) in the
    toy-fitted subspaces; the toy-ranked head groups; and random curves 10-19 for phase H's sweep null."""
    prose = [json.loads(line) for line in open(HERE / "bank_prose.jsonl")]
    by_uid = {r["uid"]: r for r in prose}
    pairs = [(r, by_uid[f"{r['uid']}_hi"]) for r in prose if r["kind"] == "prose_base"]
    groups = json.loads((HERE / "heads_rank.json").read_text())["groups"]
    records = []
    res = eng.run([to_row(hi) for _, hi in pairs])
    records += [{"exp": "text", "uid": hi["uid"], "y": float(res["y"][b])} for b, (_, hi) in enumerate(pairs)]
    for L in E_LAYERS:
        tb = np.load(HERE / f"bundles/C_bases_L{L:02d}.npz")
        subspaces = {"dpc4": tb["dpc"], "curve": Curve(L).U, "own16": Curve(L, "own16_", "f").U}
        subspaces |= {f"rand{k}": R for k, R in enumerate(tb["rand"])}
        for base, hi in tqdm(pairs, desc=f"I patches L{L}", mininterval=30):
            for direction, b, src in (("up", base, hi), ("down", hi, base)):
                p = b["pos"]["horizon_last"]
                span = list(range(b["pos"]["horizon_first"], p + 1))
                S = source_states(eng, src, L, span)
                arms = {"full_last": [ResidualEdit(L, p, target=S[-1])],
                        "full_span": [ResidualEdit(L, q, target=S[j]) for j, q in enumerate(span)],
                        "curve_out": [ResidualEdit(L, p, target=S[-1], basis=subspaces["curve"], mode="out")]}
                arms |= {n: [ResidualEdit(L, p, target=S[-1], basis=U)] for n, U in subspaces.items()}
                names = ["none"] + list(arms)
                res = eng.run([to_row(b)] + [to_row(b, arms[a]) for a in names[1:]])
                records += [{"exp": "patch", "pair": base["uid"], "dir": direction, "layer": L, "arm": a,
                             "y": float(res["y"][k])} for k, a in enumerate(names)]
    for base, hi in tqdm(pairs, desc="I heads", mininterval=30):
        for direction, b, src in (("up", base, hi), ("down", hi, base)):
            cache = eng.run([to_row(src)], capture_o_proj=True)["o_proj"][0]
            after = list(range(b["pos"]["horizon_first"], b["pos"]["answer"] + 1))
            rows, names = [to_row(b)], ["none"]
            for name, heads in groups.items():
                by_layer = {}
                for L, h in heads:
                    by_layer.setdefault(L, []).append(h)
                rows.append(to_row(b, [HeadPatch(L, hs, after, cache[L]) for L, hs in by_layer.items()]))
                names.append(name)
            for chunk_rows, chunk_names in zip(batched(rows, 16), batched(names, 16)):
                res = eng.run(chunk_rows)
                records += [{"exp": "heads", "pair": base["uid"], "dir": direction, "group": n,
                             "y": float(res["y"][k])} for k, n in enumerate(chunk_names)]
    jobs = []
    for L in E_LAYERS:
        for j in range(H_RANDOM, 2 * H_RANDOM):
            c = Curve(L, f"rand{j}_")
            for r in (r for r in prose if r["kind"] == "prose_base"):
                for t in c.sweep():
                    jobs.append(({"exp": "h_sweep", "curve": f"rand{j}", "uid": r["uid"], "layer": L, "t": float(t)},
                                 sweep_rows(r, L, c, {"horizon_last": t})))
    for chunk in tqdm(list(batched(jobs, 32)), desc="I sweeps", mininterval=30):
        res = eng.run([row for _, row in chunk])
        records += [rec | {"y": float(res["y"][b])} for b, (rec, _) in enumerate(chunk)]
    write_jsonl(out / "I.jsonl", records)
    log(f"I: {len(records)} runs")


# ---- J: plainly asking (an instruction to be more long- or short-term, horizon unchanged) ----

def phase_j(eng, _bank, out: Path):
    rows = [json.loads(line) for line in open(HERE / "bank_instruct.jsonl")]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    records = []
    for chunk in tqdm(list(batched(order, 32)), desc="J", mininterval=30):
        res = eng.run([to_row(rows[i]) for i in chunk])
        records += [{"i": i, "uid": rows[i]["uid"], "kind": rows[i]["kind"], **rows[i]["meta"],
                     "y": float(res["y"][b]), "mass": float(res["mass"][b])} for b, i in enumerate(chunk)]
    records.sort(key=lambda r: r["i"])
    write_jsonl(out / "J.jsonl", records)
    log(f"J: {len(records)} rows")


PHASES = {"A": phase_a, "B": phase_b, "C": phase_c, "D": phase_d, "E": phase_e, "F": phase_f, "G": phase_g,
          "H": phase_h, "I": phase_i, "J": phase_j}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    log(f"loading {args.model}")
    eng = load(args.model)
    bank = load_bank()
    for ph in args.phase:
        log(f"phase {ph} start")
        PHASES[ph](eng, bank, out)
    log("done")


if __name__ == "__main__":
    main()
