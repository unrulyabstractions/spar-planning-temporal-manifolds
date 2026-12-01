"""Head groups for phase G from phase D (CPU): top-k heads by their share of the text effect on D's pairs, layer
bands, and heads chosen by attention alone (mean attention from the answer to the horizon's unit token).

    ~/miniconda3/envs/mp/bin/python rank_heads.py ~/SPAR/results/cd/cd
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ATTENTION_CUT = 0.05
KEYS = ["horizon_first", "horizon_last", "near_first", "near_last", "far_first", "far_last", "prompt_end", "answer"]


def main():
    results = Path(sys.argv[1]).expanduser()
    frac = np.load(results / "D_frac.npy")[0]                  # after the horizon: [L, H]
    n_layers, n_heads = frac.shape
    order = np.argsort(-frac.ravel())
    def heads(idx):
        return [[int(i // n_heads), int(i % n_heads)] for i in idx]
    groups = {f"top{k}": heads(order[:k]) for k in (1, 3, 5, 10, 20, 40, 80)}
    groups["bottom10"] = heads(order[::-1][:10])
    for lo, hi in ((0, 17), (18, 25), (26, 35)):
        groups[f"layers{lo}-{hi}"] = [[L, h] for L in range(lo, hi + 1) for h in range(n_heads)]
    att = np.load(results / "D_attn.npz")
    A = np.stack([att[u] for u in att.files]).astype(np.float32).mean(0)   # [L, keys, H]
    to_h = A[:, KEYS.index("horizon_last"), :]
    groups["attend_horizon"] = [[int(L), int(h)] for L, h in zip(*np.where(to_h >= ATTENTION_CUT))]
    to_far = A[:, KEYS.index("far_last"), :]
    groups["attend_far"] = [[int(L), int(h)] for L, h in zip(*np.where(to_far >= ATTENTION_CUT))]
    (HERE / "heads_rank.json").write_text(json.dumps({"groups": groups}))
    print({k: len(v) for k, v in groups.items()})
    print("attend_horizon:", groups["attend_horizon"])
    print("attend_far:", groups["attend_far"])


if __name__ == "__main__":
    main()
