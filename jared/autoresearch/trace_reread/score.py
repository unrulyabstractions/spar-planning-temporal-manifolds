"""Run trace_reread's teacher-forcing plan on the box (SPEC.md): each condition's rows scored in fp32 (TF32 matmuls)
under its prompt state, y = logit(far) - logit(near) at the position after the reasoning. No generation.

Writes <out>/<set>/<condition>.jsonl (one row per item and sign) and skips conditions already written, so a rerun
resumes. Before each condition it checks the time left against the slowest condition so far and stops cleanly if
the next one might not finish before the deadline.

Usage (box, from the repo root, PYTHONPATH=prompt_bank:steering:evaluation):
  /venv/main/bin/python -u jared/autoresearch/trace_reread/score.py <deadline unix> --out /workspace/results/trace_reread
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "steering"), str(ROOT / "prompt_bank")]
import patching  # noqa: E402
import replay_eval as rv  # noqa: E402
import trace_edit as te  # noqa: E402

SETS = ["P", "S1", "S2", "S3", "S4"]
FIRST = ["base", "C"]                       # the gate: rerun and compare with the stored readouts first
DPC_BASIS = ROOT / "jared/autoresearch/scratch/think3_delta_basis_L16.npz"


def edits_for(patch_kind: str):
    """The prompt-state edits of one set: the patch, the text rewrite and the random-direction nulls, which share
    the patch's source states."""
    basis = np.load(DPC_BASIS)["Vt"][:4] if patch_kind == "dpc4" else None
    patch = patching.PatchEdit(basis, source="unit")
    full_sources = patch if basis is None else patching.PatchEdit(source="unit")
    edits = {"noop": None, "patch": patch, "text": patching.TextEdit("unit")}
    edits.update({f"null:{i}": patching.RandomDeltaEdit(i, source="unit") for i in range(6)})
    return edits, full_sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deadline", type=int)
    ap.add_argument("--out", default="/workspace/results/trace_reread")
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    rv.set_tf32(True)
    M = None
    slowest = 0.0
    for name in a.sets:
        with gzip.open(HERE / "inputs" / f"plan_{name}.json.gz", "rt") as f:
            plan = json.load(f)
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        if M is None:
            M = rv.Model(rv.run_settings(ROOT / plan["run"])["model_id"])
        rep = rv.Replayer(M, ROOT / plan["run"], ROOT / plan["bank"].rsplit("/", 1)[0], True, plan["layer"], a.batch,
                          "horizon")
        items = {it["uid"]: it for it in rv.read_jsonl(ROOT / plan["items"]) if it["uid"] in set(plan["uids"])}
        edits, full_sources = edits_for(plan["patch"])
        conds = sorted(plan["conditions"], key=lambda c: (c["name"] not in FIRST, FIRST.index(c["name"])
                                                          if c["name"] in FIRST else 0))
        with rv.weights_in(M.model, "float32"):
            for c in conds:
                path = out / f"{c['name']}.jsonl"
                if path.exists():
                    continue
                left = a.deadline - time.time()
                if left < 1.5 * slowest + 60:
                    print(f"== {time.strftime('%H:%M:%S')} stop before {name}/{c['name']}: {left / 60:.1f} min left, "
                          f"slowest condition {slowest / 60:.1f} min", flush=True)
                    return
                t0 = time.time()
                edit = edits[c["prompt"]]
                if isinstance(edit, patching.RandomDeltaEdit):
                    full_sources.prepare(rep, list(items.values()), "horizon_last", plan["layer"])
                    edit.share_sources(full_sources)
                rows = te.score_rows(rep, items, c["rows"], edit)
                rv.write_jsonl_atomic(path, rows)
                dt = time.time() - t0
                slowest = max(slowest, dt)
                ys = {s: np.mean([r["y"] for r in rows if r["sign"] == s]) for s in sorted({r["sign"] for r in rows})}
                print(f"== {time.strftime('%H:%M:%S')} {name}/{c['name']}: {len(rows)} rows, mean y "
                      + ", ".join(f"{s:+d}: {v:+.2f}" for s, v in ys.items()) + f", {dt / 60:.1f} min", flush=True)
    print(f"== {time.strftime('%H:%M:%S')} all sets done", flush=True)


if __name__ == "__main__":
    main()
