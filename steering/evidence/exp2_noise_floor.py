"""Experiment 2 (PLAN.md): how precisely is the unsteered switch point known? CPU only.

    cd steering && .venv/bin/python evidence/exp2_noise_floor.py

Reads the bank, the two baseline runs' responses, and the thinking-off run's stored top logits at the prelabel
site. Writes results/exp2.json and prints the table.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common as C  # noqa: E402
from steer import activations  # noqa: E402

N_BOOT = 2000


def stored_y(run: str, bank: dict, tok) -> dict[str, float]:
    """y = logit(far label) - logit(near label) at the prelabel site of the stored reply, from the top logits kept
    by extract.py. The other label's token is the chosen label's token with the label character swapped."""
    d = C.STEERING / "activations" / run
    ids, logits = activations.top_logits(d)
    out = {}
    for i, row in enumerate(C.read_jsonl(d / "index.jsonl")):
        rec = bank[row["uid"]]
        chosen = row["choice_label"]
        other = next(lab for lab in rec["labels"] if lab != chosen)
        other_tokens = tok.tokenize(row["label_token"].replace(chosen[0], other[0]))
        chosen_tokens = tok.tokenize(row["label_token"])
        if len(other_tokens) != 1 or len(chosen_tokens) != 1:
            continue
        have = dict(zip(ids[i].tolist(), logits[i].tolist()))
        c, o = tok.convert_tokens_to_ids(chosen_tokens)[0], tok.convert_tokens_to_ids(other_tokens)[0]
        if c in have and o in have:
            gap = have[c] - have[o]
            out[row["uid"]] = gap if row["chosen_option"] == "far" else -gap
    return out


def main() -> None:
    bank = C.bank()
    tok = AutoTokenizer.from_pretrained("google/gemma-4-31B-it", local_files_only=True)
    ver = [u for u, r in bank.items() if r["split"] == "verification"]
    report = {}
    for name, run in (("thinking off", C.RUN_OFF), ("thinking on", C.RUN_ON)):
        resp = {r["uid"]: r for r in C.read_jsonl(C.REPO / "prompt_bank" / "runs" / run / "responses.jsonl")}
        y = stored_y(run, bank, tok)
        for subset, keep in (("all 200", lambda r: True), ("high-return 130", lambda r: C.rstar(r) >= C.HIGH_RETURN)):
            for readout in ("binary choice", "sigmoid(y)"):
                us = [u for u in ver if keep(bank[u]) and resp[u]["chosen_option"] in ("near", "far") and u in y]
                l = np.array([C.log_ratio(bank[u]) for u in us])
                p = np.array([float(resp[u]["chosen_option"] == "far") if readout == "binary choice"
                              else float(C.sigmoid(y[u])) for u in us])
                pairs = [bank[u]["pair_id"] for u in us]
                point = C.fit4(l, p)
                boots = [C.fit4(l[ix], p[ix]) for ix in C.pair_bootstrap(pairs, N_BOOT)]
                lo, hi = C.interval([b["loc"] for b in boots])
                plo, phi = C.interval([b["hi"] for b in boots])
                key = f"{name} | {subset} | {readout}"
                report[key] = {"n": len(us), "point": point, "loc_ci": [lo, hi], "half_width": (hi - lo) / 2,
                               "upper_plateau_ci": [plo, phi], "n_boot": N_BOOT,
                               "failed_fits": int(sum(not np.isfinite(b["loc"]) for b in boots))}
                print(f"{key:48s} n={len(us):3d}  switch {point['loc']:+.3f}  95% [{lo:+.3f}, {hi:+.3f}]  "
                      f"half-width {(hi - lo) / 2:.3f}  plateaus {point['lo']:.2f}/{point['hi']:.2f} "
                      f"(upper 95% [{plo:.2f}, {phi:.2f}])  slope {point['slope']:.0f}", flush=True)
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "exp2.json").write_text(json.dumps(report, indent=2) + "\n")
    hw = report["thinking off | high-return 130 | binary choice"]["half_width"]
    hw_y = report["thinking off | high-return 130 | sigmoid(y)"]["half_width"]
    print(f"\nPLAN rule (thinking off, high-return items): half-width {hw:.3f} (binary), {hw_y:.3f} (sigmoid(y)); "
          f"supports if <= 0.10, against if > 0.15")


if __name__ == "__main__":
    main()
