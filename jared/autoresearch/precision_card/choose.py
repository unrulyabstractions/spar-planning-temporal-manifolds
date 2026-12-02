"""Stage C of SPEC.md: choose the layer (L8 / L16) and mode (set / shift) of the source-free edit, thinking off, on
T0 verification offset 0 (never the held-out offset-1 items).

Per layer: the delta basis (replay_eval.delta_basis) and the map's rung states (replay_eval.rung_states) on the CAA
bundle's fit prompts, saved where the main run reads them. Then, thinking off with "I choose:" prefilled, one forward
pass per item and condition, y = logit(far label) - logit(near label) at the next token:
  text   the horizon rewritten one unit rung up / down (no hook): what a real change of the stated horizon does
  full   the donor patch: the unit-stepped prompt's whole state at the unit token
  dpc4   the donor patch inside the top 4 delta directions
  set / shift   the source-free edit (patching.SourceFreeEdit), dpc4 basis
Odd effect = (y(+1) - y(-1)) / 2, averaged over each option order. The rule (SPEC): the (layer, mode) whose
source-free odd effect is largest. Writes <out>/choose.json.

Usage (box): choose.py --bank B --run R --methods-root M --pairs P --out O [--layers 8 16]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "steering"), str(ROOT / "prompt_bank")]
import patching  # noqa: E402
import replay_eval as rv  # noqa: E402

K = 4


def label_parts(label: str) -> tuple[str, str]:
    """Assistant prefix and the label token to read: letters follow "I choose:" as " a"; digits follow "I choose: "
    as "1" (Qwen splits " 1" into " " + "1"). As curve_decision/bank.py."""
    core = label.rstrip(")")
    return ("I choose: ", core) if core.isdigit() else ("I choose:", " " + core)


def off_row(tok, chat_text, row: dict, text: str | None = None) -> dict:
    """Thinking-off model input for a bank row, or for `text` (its prompt rewritten, read with no hook, so no unit
    index), with the unit token's index and the label ids."""
    original = text is None
    text = row["text"] if original else text
    labels = row["labels"]
    near_label, far_label = (labels[0], labels[1]) if row["near_first"] else (labels[1], labels[0])
    prefix, near_tok = label_parts(near_label)
    _, far_tok = label_parts(far_label)
    chat = chat_text(text, False)
    ids = tok(chat + prefix, add_special_tokens=False)["input_ids"]
    ids_near, ids_far = (tok(t, add_special_tokens=False)["input_ids"] for t in (near_tok, far_tok))
    if len(ids_near) != 1 or len(ids_far) != 1:
        raise ValueError(f"{row['uid']}: a label is not one token")
    unit = patching.find_horizon(tok, chat, text, row["horizon"]).token_indices[-1] if original else None
    return {"uid": row["uid"], "ids": ids, "unit": unit, "near_id": ids_near[0], "far_id": ids_far[0],
            "near_first": row["near_first"]}


def readout(rep, rows: list[dict], edit=None, x: float = 0.0, layer: int | None = None) -> np.ndarray:
    """y per row, thinking off, with `edit` at request x written at each row's unit token (no edit: plain pass)."""
    from steer.hooks import steering

    def steer(batch):
        return steering(rep.M.model, edit, x, layer, patching.token_mask([[rows[i]["unit"]] for i in batch]),
                        rows=[{"uid": rows[i]["uid"]} for i in batch])

    with torch.no_grad():
        lg = rep._last_logits([r["ids"] for r in rows], steer if edit is not None else None)
    idx = torch.arange(len(rows), device=lg.device)
    far = torch.tensor([r["far_id"] for r in rows], device=lg.device)
    near = torch.tensor([r["near_id"] for r in rows], device=lg.device)
    return (lg[idx, far] - lg[idx, near]).cpu().numpy()


def odd_effect(y_plus: np.ndarray, y_minus: np.ndarray, rows: list[dict]) -> float:
    return rv.order_balanced_mean((y_plus - y_minus) / 2, rows)


def conditions(rep, bank: dict, items: list[dict], rows: list[dict], layer: int, delta: dict, states: dict) -> dict:
    """Odd effect of each condition at one layer (see the module doc)."""
    tok, chat_text = rep.M.tok, rep.M.lcm.chat_text
    out = {}
    text_rows = {s: [off_row(tok, chat_text, bank[it["uid"]],
                             patching.with_horizon(bank[it["uid"]]["text"], bank[it["uid"]]["horizon"],
                                                   patching.unit_stepped_horizon(bank[it["uid"]]["horizon"], s)))
                     for it in items] for s in (1, -1)}
    out["text"] = odd_effect(readout(rep, text_rows[1]), readout(rep, text_rows[-1]), rows)
    basis = delta["Vt"][:K]
    hmap = patching.HorizonMap(basis, states["states"], [str(h) for h in states["horizons"]])
    edits = {"full": patching.PatchEdit(source="unit"), "dpc4": patching.PatchEdit(basis, source="unit"),
             "set": patching.SourceFreeEdit(hmap, "set"), "shift": patching.SourceFreeEdit(hmap, "shift")}
    for name, edit in edits.items():
        edit.prepare(rep, items, "horizon_last", layer)
        out[name] = odd_effect(readout(rep, rows, edit, 1.0, layer), readout(rep, rows, edit, -1.0, layer), rows)
    return out


def choose(table: dict) -> tuple[int, str]:
    """The SPEC's rule: the (layer, mode) with the largest source-free odd effect."""
    return max(((int(L), m) for L in table for m in ("set", "shift")), key=lambda lm: table[str(lm[0])][lm[1]])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bank", required=True), p.add_argument("--run", required=True)
    p.add_argument("--items", required=True, help="items.jsonl (offset-0 pairs are read from it)")
    p.add_argument("--methods-root", required=True, help="dir with m/L<layer>/ CAA bundles (their fit prompts)")
    p.add_argument("--pairs", required=True, help="the offset-0 pair ids")
    p.add_argument("--layers", type=int, nargs="+", default=[8, 16])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    from steer.methods import load
    out = Path(args.out)
    rv.set_tf32(True)
    settings = rv.run_settings(Path(args.run))
    M = rv.Model(settings["model_id"])
    bank = {r["uid"]: r for r in rv.read_jsonl(Path(args.bank) / "prompts.jsonl")}
    wanted = Path(args.pairs).read_text().split()
    items = [it for it in rv.read_jsonl(Path(args.items))
             if it["split"] == "verification" and str(it["pair_id"]) in wanted]
    assert len(items) == 2 * len(wanted), (len(items), len(wanted))
    rows = [off_row(M.tok, M.lcm.chat_text, bank[it["uid"]]) for it in items]
    table, t0 = {}, time.time()
    with rv.weights_in(M.model, "float32"):
        y0 = readout(rv.Replayer(M, Path(args.run), Path(args.bank), True, args.layers[0], 8, "horizon"), rows)
        for L in args.layers:
            rep = rv.Replayer(M, Path(args.run), Path(args.bank), True, L, 8, "horizon")
            fit = [r["uid"] for r in load(rv.method_dirs(Path(args.methods_root) / f"L{L}")["caa"]).fit_uids()]
            dpath, spath = out / f"delta_basis_L{L}.npz", out / f"map_states_L{L}.npz"
            if not dpath.exists():
                np.savez(dpath, **{k: np.asarray(v) for k, v in rv.delta_basis(rep, fit, "horizon_last", L).items()})
            if not spath.exists():
                np.savez(spath, **rv.rung_states(rep, fit, "horizon_last", L))
            table[str(L)] = conditions(rep, bank, items, rows, L, dict(np.load(dpath)), dict(np.load(spath)))
            print(f"L{L}: " + ", ".join(f"{k} {v:+.2f}" for k, v in table[str(L)].items())
                  + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    layer, mode = choose(table)
    result = {"layer": layer, "mode": mode, "odd_effect": table, "n_items": len(items),
              "unedited_mean_y": float(np.mean(y0)), "rule": "largest source-free odd effect (SPEC.md stage C)"}
    rv.write_json(out / "choose.json", result)
    print(f"chosen: L{layer} {mode}")


if __name__ == "__main__":
    main()
