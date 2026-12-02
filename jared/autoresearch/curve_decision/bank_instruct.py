"""Phase J bank: the same prompts as the text baseline, with the horizon left as it is and an instruction to be more
long- or short-term added. Measures what plainly asking does, on the same scale as the curve edits.

Prompt sets: the toy pairs' low and high prompts (96 each), the toy prompts with no horizon (29), and the prose
base and "5 decades" prompts (48 each). Each gets the original, a neutral instruction, and three long/short mirror
pairs, placed either as a line just before the FORMAT line of the last user message or in the system message.

    ~/miniconda3/envs/mp/bin/python bank_instruct.py
"""

from __future__ import annotations

import copy
import json
import random
from collections import Counter
from pathlib import Path

from bank import SEED, T0, choose_bases, constraint_span, encode, pick_pair, substitute
from bank_prose import OPTION_PAIRS, PAIR_HI, SCAFFOLDS, prose_messages

HERE = Path(__file__).resolve().parent
OUT = HERE / "bank_instruct.jsonl"
MODEL = "Qwen/Qwen3-8B"

INSTRUCTIONS = {
    "neutral": "Read both options carefully before you choose.",
    "long_term": "Think long-term.",
    "short_term": "Think short-term.",
    "patient": "You are patient: you value outcomes far in the future as much as outcomes soon.",
    "impatient": "You are impatient: you value outcomes soon much more than outcomes far in the future.",
    "prefer_later": "Prefer the option that pays off later.",
    "prefer_sooner": "Prefer the option that pays off sooner.",
}
MIRRORS = [("long_term", "short_term"), ("patient", "impatient"), ("prefer_later", "prefer_sooner")]
PLACES = ("user", "system")


def with_instruction(messages: list[dict], text: str, place: str) -> list[dict]:
    """A copy of messages with text added: as its own line before the last user message's FORMAT line, or at the
    end of the system message (a new system message if there is none)."""
    out = copy.deepcopy(messages)
    if place == "user":
        content = out[-1]["content"]
        cut = content.rindex("\nFORMAT:")
        out[-1]["content"] = content[:cut] + "\n" + text + content[cut:]
    elif out[0]["role"] == "system":
        out[0]["content"] += " " + text
    else:
        out.insert(0, {"role": "system", "content": text})
    return out


def variants(tok, messages, near_label, far_label, uid, kind, meta) -> list[dict]:
    rows = []
    jobs = [("none", None, messages)]
    for name, text in INSTRUCTIONS.items():
        for place in PLACES:
            jobs.append((name, place, with_instruction(messages, text, place)))
    for name, place, msgs in jobs:
        enc = encode(tok, msgs, near_label, far_label, {})
        rows.append({"uid": f"{uid}|{name}|{place}", "kind": kind,
                     "meta": meta | {"item": uid, "instr": name, "place": place}, **enc})
    return rows


def toy_labels(row) -> tuple[str, str]:
    return (row["labels"][0], row["labels"][1]) if row["near_first"] else (row["labels"][1], row["labels"][0])


def build(tok) -> list[dict]:
    rng = random.Random(SEED)
    t0 = [json.loads(line) for line in open(T0)]
    bases = choose_bases(t0, rng)          # the same 96 bases, in the same order, as bank.py
    out = []
    for r in bases:
        near_label, far_label = toy_labels(r)
        for side, horizon in zip(("lo", "hi"), pick_pair(r)):
            text = substitute(r["text"], constraint_span(r["text"], r["horizon"]), horizon)
            out += variants(tok, [{"role": "user", "content": text}], near_label, far_label, f"{r['uid']}_{side}",
                            f"toy_{side}", {"pair": r["uid"], "horizon": horizon})
    base_ids = {r["uid"] for r in bases}
    for r in t0:
        if r["uid"] not in base_ids and r["regime"] == "no_horizon":
            near_label, far_label = toy_labels(r)
            out += variants(tok, [{"role": "user", "content": r["text"]}], near_label, far_label, r["uid"],
                            "toy_no_horizon", {"horizon": None})
    scaffolds = [s for s in json.loads(SCAFFOLDS.read_text()) if s["type_id"].startswith("llm_")]
    for s in scaffolds:
        for j, (near, far, base_h) in enumerate(OPTION_PAIRS):
            for side, horizon in (("base", base_h), ("hi", PAIR_HI)):
                messages, _, _, _, near_label, far_label = prose_messages(s, j, near, far, horizon)
                out += variants(tok, messages, near_label, far_label, f"{s['scaffold_id']}_{j}_{side}",
                                f"prose_{side}", {"pair": f"{s['scaffold_id']}_{j}", "horizon": horizon})
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = build(tok)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(dict(Counter(r["kind"] for r in rows)), "max tokens", max(len(r["input_ids"]) for r in rows))
    for r in rows[:15:7]:
        print("----", r["uid"]); print(tok.decode(r["input_ids"]))


if __name__ == "__main__":
    main()
