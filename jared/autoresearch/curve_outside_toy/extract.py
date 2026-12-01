"""Box script: one forward pass of Qwen3-8B (bf16) per prompt of `banks.jsonl`, keeping the residual stream after
blocks 8, 16, 24 and 32 (= hidden_states[L], the fit's convention) at every site.

The input ids come from `banks.jsonl` unchanged (rendered and located locally by make_banks.py). Writes to --out:
`L{08,16,24,32}.npy` [n_sites, 4096] float32 in site order, `sites.jsonl` (one line per site: the prompt's uid,
bank, cls, meta and the site's fields) and `extract.json` (model, revision, timing).

    /venv/main/bin/python -u extract.py --banks banks.jsonl --out /workspace/results/curve
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

LAYERS = (8, 16, 24, 32)
MODEL = "Qwen/Qwen3-8B"


def site_records(rows):
    """One record per site, in the order the arrays are written."""
    return [{"uid": r["uid"], "bank": r["bank"], "cls": r["cls"], "meta": r["meta"], **s}
            for r in rows for s in r["sites"]]


def main():
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts only (smoke test)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.banks.open()][: args.limit]
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    n_sites = sum(len(r["sites"]) for r in rows)
    arrays = {L: np.zeros((n_sites, model.config.hidden_size), dtype=np.float32) for L in LAYERS}

    t0, k = time.time(), 0
    with torch.no_grad():
        for r in tqdm(rows, desc="prompts", mininterval=10):
            ids = torch.tensor([r["input_ids"]], device="cuda")
            hidden = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            index = torch.tensor([s["token_index"] for s in r["sites"]], device="cuda")
            for L in LAYERS:
                arrays[L][k:k + len(index)] = hidden[L][0, index].float().cpu().numpy()
            k += len(index)

    for L in LAYERS:
        np.save(args.out / f"L{L:02d}.npy", arrays[L])
    with (args.out / "sites.jsonl").open("w") as f:
        for rec in site_records(rows):
            f.write(json.dumps(rec) + "\n")
    info = {"model": MODEL, "revision": getattr(model.config, "_commit_hash", None), "dtype": "bfloat16",
            "layers": LAYERS, "n_prompts": len(rows), "n_sites": n_sites, "seconds": round(time.time() - t0, 1),
            "torch": torch.__version__}
    (args.out / "extract.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
