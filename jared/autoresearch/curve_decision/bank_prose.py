"""Prose bank for phase H: E21's 24 llm_* scaffolds with the horizon stated in their own cue sentence, two option
pairs each, the horizon swept in text. Writes bank_prose.jsonl in bank.jsonl's row format.

    ~/miniconda3/envs/mp/bin/python bank_prose.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JARED = HERE.parents[1]
sys.path.insert(0, str(JARED))
sys.path.insert(0, str(HERE.parent / "curve_outside_toy"))

from make_banks import duration_log10_days, render  # noqa: E402
from spar_horizon.eval_types.boundary import fill_messages, last_user_with_format  # noqa: E402

from bank import label_parts, token_span  # noqa: E402

SCAFFOLDS = JARED / "spar_horizon/eval_types/data/boundary_scaffolds.json"
OUT = HERE / "bank_prose.jsonl"
MODEL = "Qwen/Qwen3-8B"
# (near, far, base horizon between them); the base is in the near-only regime
OPTION_PAIRS = [("1 month", "5 years", "1 year"), ("3 months", "10 years", "2 years")]
HORIZON_SWEEP = ["1 week", "2 weeks", "1 month", "3 months", "6 months", "1 year", "2 years", "3 years", "5 years",
                 "10 years", "20 years", "50 years", "100 years"]
PAIR_HI = "5 decades"     # same token count as the base horizons ("1 year", "2 years"), 50 years
NEAR_REWARD, FAR_REWARD = "5,000", "20,000"


def prose_messages(scaffold, j, near, far, horizon):
    """The scaffold's messages with the options and horizon filled in, the options text, its two lines (in shown
    order), whether near is shown first, and the near and far labels."""
    lines = [f"{NEAR_REWARD} dollars in {near}.", f"{FAR_REWARD} dollars in {far}."]
    near_first = j % 2 == 0
    if not near_first:
        lines.reverse()
    options = f"a) {lines[0]}\nb) {lines[1]}"
    messages = last_user_with_format(fill_messages(scaffold, options, horizon_text=horizon), ["a", "b"])
    near_label, far_label = ("a)", "b)") if near_first else ("b)", "a)")
    return messages, options, lines, near_first, near_label, far_label


def prose_row(tok, scaffold, j, near, far, horizon, kind, uid):
    messages, options, lines, near_first, near_label, far_label = prose_messages(scaffold, j, near, far, horizon)
    prefix, near_tok = label_parts(near_label)
    _, far_tok = label_parts(far_label)
    chat = render(tok, messages)
    cue = scaffold["cue"].replace("{horizon}", horizon)
    if chat.count(cue) != 1 or chat.count(options) != 1:
        raise ValueError(f"{uid}: cue or options not found once")
    h0 = chat.index(cue) + scaffold["cue"].index("{horizon}")
    o0 = chat.index(options)
    spans = {"horizon": (h0, h0 + len(horizon))}
    for name, delay in (("near", near), ("far", far)):
        line = lines[0] if (name == "near") == near_first else lines[1]
        a = o0 + options.index(line) + line.index(delay)
        spans[name] = (a, a + len(delay))
    text = chat + prefix
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = {}
    for name, (a, b) in spans.items():
        pos[name + "_first"], pos[name + "_last"] = token_span(enc["offset_mapping"], a, b)
    pos["prompt_end"] = len(tok(chat, add_special_tokens=False)["input_ids"]) - 1
    pos["answer"] = len(enc["input_ids"]) - 1
    label_ids = {n: tok(p, add_special_tokens=False)["input_ids"][0] for n, p in (("near", near_tok), ("far", far_tok))}
    meta = {"base": f"{scaffold['scaffold_id']}_{j}", "type": scaffold["type_id"], "near_delay": near,
            "far_delay": far, "horizon": horizon, "t_h": duration_log10_days(horizon),
            "t_near": duration_log10_days(near), "t_far": duration_log10_days(far)}
    return {"uid": uid, "kind": kind, "meta": meta, "input_ids": enc["input_ids"], "pos": pos, "label_ids": label_ids}


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    scaffolds = [s for s in json.loads(SCAFFOLDS.read_text()) if s["type_id"].startswith("llm_")]
    rows = []
    for s in scaffolds:
        for j, (near, far, base_h) in enumerate(OPTION_PAIRS):
            b = f"{s['scaffold_id']}_{j}"
            rows.append(prose_row(tok, s, j, near, far, base_h, "prose_base", b))
            for h in HORIZON_SWEEP:
                rows.append(prose_row(tok, s, j, near, far, h, "prose_h_sweep", f"{b}_h:{h}"))
            hi = prose_row(tok, s, j, near, far, PAIR_HI, "prose_hi", f"{b}_hi")
            if len(hi["input_ids"]) != len(rows[-len(HORIZON_SWEEP) - 1]["input_ids"]):
                raise ValueError(f"{b}: {PAIR_HI!r} changes the token count")
            rows.append(hi)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "rows; max tokens", max(len(r["input_ids"]) for r in rows))
    r = rows[0]
    print({k: tok.decode([r["input_ids"][p]]) for k, p in r["pos"].items()})


if __name__ == "__main__":
    main()
