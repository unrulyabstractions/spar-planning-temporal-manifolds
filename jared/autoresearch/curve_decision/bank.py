"""Prompt bank for SPEC.md §3: T0 bases with horizon and far-delay sweeps, same-length horizon pairs, fit prompts,
and the persona prompts with a far-delay sweep. Writes bank.jsonl (token ids, positions, label ids per row).

    ~/miniconda3/envs/mp/bin/python bank.py
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "curve_outside_toy"))

from make_banks import duration_log10_days, render  # noqa: E402

T0 = REPO / "prompt_bank/data/t0_s0/prompts.jsonl"
PERSONAS = HERE.parent / "curve_outside_toy/banks.jsonl"
OUT = HERE / "bank.jsonl"
MODEL = "Qwen/Qwen3-8B"
SEED = 0
N_BASES = 96
N_FIT_PAIRS = 240

HORIZON_SWEEP = ["1 day", "1 week", "2 weeks", "1 month", "3 months", "6 months", "1 year", "2 years", "3 years",
                 "5 years", "7 years", "10 years", "20 years", "50 years", "100 years", "300 years"]
FAR_SWEEP = ["1 month", "2 months", "3 months", "6 months", "1 year", "2 years", "3 years", "5 years", "10 years",
             "20 years", "50 years", "100 years"]
# Same token count (" ", digit, unit) for every pair member, so text positions align for source patches.
PAIR_UNITS = ["day", "week", "month", "year", "decade", "century"]
PAIR_CANDIDATES = [f"{n} {u}" if n == 1 else f"{n} {u}s".replace("centurys", "centuries")
                   for u in PAIR_UNITS for n in range(1, 10)]


def label_parts(label: str) -> tuple[str, str]:
    """Assistant prefix and the label token string to read: letters follow `I choose:` as ' a'; digits follow
    `I choose: ` as '1' (Qwen splits ' 1' into ' ' + '1')."""
    core = label.rstrip(")")
    if core.isdigit():
        return "I choose: ", core
    return "I choose:", " " + core


def token_span(offsets, start: int, end: int) -> tuple[int, int]:
    """First and last token overlapping characters [start, end); the last token must end inside the span."""
    hits = [k for k, (a, b) in enumerate(offsets) if a < end and b > start]
    if not hits:
        raise ValueError("no token overlaps the span")
    if offsets[hits[-1]][1] > end:
        raise ValueError("the span's last token runs past it")
    return hits[0], hits[-1]


def encode(tok, messages, near_label: str, far_label: str, spans: dict[str, tuple[int, int]]) -> dict:
    """Token ids of render + assistant prefix, the token spans of the named character spans of the *last user
    message*, the prompt-end and answer positions, and the two label token ids."""
    prefix, near_tok = label_parts(near_label)
    _, far_tok = label_parts(far_label)
    chat = render(tok, messages)
    text = chat + prefix
    content = messages[-1]["content"]
    if chat.count(content) != 1:
        raise ValueError("user message not found once")
    base = chat.index(content)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    n_chat = len(tok(chat, add_special_tokens=False)["input_ids"])
    if ids[:n_chat] != tok(chat, add_special_tokens=False)["input_ids"]:
        raise ValueError("the prefix changed the render's tokens")
    pos = {}
    for name, (a, b) in spans.items():
        first, last = token_span(offsets, base + a, base + b)
        pos[name + "_first"], pos[name + "_last"] = first, last
    pos["prompt_end"] = n_chat - 1
    pos["answer"] = len(ids) - 1
    label_ids = {}
    for name, piece in (("near", near_tok), ("far", far_tok)):
        got = tok(piece, add_special_tokens=False)["input_ids"]
        if len(got) != 1:
            raise ValueError(f"label {piece!r} is {len(got)} tokens")
        label_ids[name] = got[0]
    return {"input_ids": ids, "pos": pos, "label_ids": label_ids}


# ---- T0 rows ----

def option_line_span(text: str, delay: str, reward: int) -> tuple[int, int]:
    """Character span of the delay in its option line ('a) 200,000 dollars in 2 years.')."""
    m = re.search(rf"^\S+ {format(reward, ',')} \w+ in ({re.escape(delay)})\.$", text, re.MULTILINE)
    if not m:
        raise ValueError(f"option line for {delay!r} not found")
    return m.span(1)


def constraint_span(text: str, horizon: str) -> tuple[int, int]:
    line_start = text.index("CONSTRAINT:")
    line_end = text.index("\n", line_start)
    line = text[line_start:line_end]
    if line.count(horizon) != 1:
        raise ValueError("horizon not once in the CONSTRAINT line")
    a = line_start + line.index(horizon)
    return a, a + len(horizon)


def substitute(text: str, span: tuple[int, int], new: str) -> str:
    return text[:span[0]] + new + text[span[1]:]


def t0_row(tok, row: dict, text: str, horizon: str | None, far_delay: str, uid: str, kind: str, extra=None) -> dict:
    near_label, far_label = (row["labels"][0], row["labels"][1]) if row["near_first"] else (row["labels"][1],
                                                                                             row["labels"][0])
    spans = {"near": option_line_span(text, row["near"]["delay"], row["near"]["reward"]),
             "far": option_line_span(text, far_delay, row["far"]["reward"])}
    if horizon is not None:
        spans["horizon"] = constraint_span(text, horizon)
    enc = encode(tok, [{"role": "user", "content": text}], near_label, far_label, spans)
    meta = {"base": row["uid"], "regime": row["regime"], "near_delay": row["near"]["delay"], "far_delay": far_delay,
            "t_near": duration_log10_days(row["near"]["delay"]), "t_far": duration_log10_days(far_delay),
            "horizon": horizon, "t_h": duration_log10_days(horizon) if horizon else None,
            "label_style": "digit" if row["labels"][0][0].isdigit() else "letter"}
    return {"uid": uid, "kind": kind, "meta": meta | (extra or {}), **enc}


def with_horizon(tok, row, horizon, uid, kind, extra=None):
    text = substitute(row["text"], constraint_span(row["text"], row["horizon"]), horizon)
    return t0_row(tok, row, text, horizon, row["far"]["delay"], uid, kind, extra)


def with_far(tok, row, far_delay, uid, kind):
    span = option_line_span(row["text"], row["far"]["delay"], row["far"]["reward"])
    text = substitute(row["text"], span, far_delay)
    return t0_row(tok, row, text, row["horizon"], far_delay, uid, kind)


def pick_pair(row) -> tuple[str, str] | None:
    """(H_lo, H_hi): H_lo between the two delays (closest to their geometric middle; else just under the far
    delay), H_hi about 0.7 decades past the far delay. Both from PAIR_CANDIDATES (same token count)."""
    t_near, t_far = duration_log10_days(row["near"]["delay"]), duration_log10_days(row["far"]["delay"])
    cands = [(duration_log10_days(c), c) for c in PAIR_CANDIDATES]
    lo = [(abs(t - (t_near + t_far) / 2), c) for t, c in cands if t_near < t < t_far - 0.15]
    hi = [(abs(t - (t_far + 0.7)), c) for t, c in cands if t > t_far + 0.3]
    if not lo or not hi:
        return None
    return min(lo)[1], min(hi)[1]


def has_parsable_horizon(row) -> bool:
    try:
        duration_log10_days(row["horizon"])
        constraint_span(row["text"], row["horizon"])
        option_line_span(row["text"], row["far"]["delay"], row["far"]["reward"])
        option_line_span(row["text"], row["near"]["delay"], row["near"]["reward"])
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def choose_bases(rows: list[dict], rng) -> list[dict]:
    """N_BASES rows with a horizon and a valid pair, spread over far delays (round robin across far-delay values)."""
    by_far = defaultdict(list)
    for r in rows:
        if r["regime"] != "no_horizon" and has_parsable_horizon(r) and pick_pair(r):
            by_far[r["far"]["delay"]].append(r)
    for v in by_far.values():
        rng.shuffle(v)
    chosen = []
    while len(chosen) < N_BASES and any(by_far.values()):
        for key in sorted(by_far, key=duration_log10_days):
            if by_far[key] and len(chosen) < N_BASES:
                chosen.append(by_far[key].pop())
    return chosen


def build(tok) -> list[dict]:
    rng = random.Random(SEED)
    t0 = [json.loads(line) for line in open(T0)]
    bases = choose_bases(t0, rng)
    base_ids = {r["uid"] for r in bases}
    out = []
    for r in bases:
        b = r["uid"]
        out.append(t0_row(tok, r, r["text"], r["horizon"], r["far"]["delay"], f"{b}", "base"))
        for h in HORIZON_SWEEP:
            out.append(with_horizon(tok, r, h, f"{b}_h:{h}", "h_sweep"))
        for f in FAR_SWEEP:
            if duration_log10_days(f) > duration_log10_days(r["near"]["delay"]):
                out.append(with_far(tok, r, f, f"{b}_f:{f}", "far_sweep"))
        lo, hi = pick_pair(r)
        out.append(with_horizon(tok, r, lo, f"{b}_lo", "pair_lo", {"pair": b}))
        out.append(with_horizon(tok, r, hi, f"{b}_hi", "pair_hi", {"pair": b}))
    fit = [r for r in t0 if r["uid"] not in base_ids]
    for r in fit:
        if r["regime"] == "no_horizon" or not has_parsable_horizon(r):
            no_h = r["regime"] == "no_horizon"
            if no_h:
                out.append(t0_row(tok, r, r["text"], None, r["far"]["delay"], r["uid"], "no_horizon"))
            continue
        out.append(t0_row(tok, r, r["text"], r["horizon"], r["far"]["delay"], r["uid"], "fit"))
    pairable = [r for r in fit if r["regime"] != "no_horizon" and has_parsable_horizon(r) and pick_pair(r)]
    rng.shuffle(pairable)
    for r in pairable[:N_FIT_PAIRS]:
        lo, hi = pick_pair(r)
        out.append(with_horizon(tok, r, lo, f"{r['uid']}_lo", "fitpair_lo", {"pair": r["uid"]}))
        out.append(with_horizon(tok, r, hi, f"{r['uid']}_hi", "fitpair_hi", {"pair": r["uid"]}))
    out += persona_rows(tok)
    return out


# ---- personas (time scale implied, options fixed: 6 months vs 3 years) ----

PERSONA_FAR = "3 years"
PERSONA_FAR_SWEEP = ["1 year", "2 years", "3 years", "5 years", "10 years", "20 years", "50 years", "100 years"]


def persona_rows(tok) -> list[dict]:
    out = []
    for line in open(PERSONAS):
        r = json.loads(line)
        if r["bank"] != "B3":
            continue
        lo, hi = r["meta"]["interval_years"]
        scale = math.log10(math.sqrt(lo * hi) * 365.25)
        for far in PERSONA_FAR_SWEEP:
            msgs = [dict(m) for m in r["messages"]]
            content = msgs[-1]["content"]
            old = f"20,000 dollars in {PERSONA_FAR}."
            if content.count(old) != 1:
                raise ValueError(f"{r['uid']}: far option not found once")
            content = content.replace(old, f"20,000 dollars in {far}.")
            msgs[-1]["content"] = content
            near_a = content.index("5,000 dollars in 6 months.") + len("5,000 dollars in ")
            far_a = content.index(f"20,000 dollars in {far}.") + len("20,000 dollars in ")
            enc = encode(tok, msgs, "a)", "b)", {"near": (near_a, near_a + len("6 months")),
                                                  "far": (far_a, far_a + len(far))})
            meta = {"scaffold": r["meta"]["scaffold_id"], "cls": r["cls"], "scale": scale,
                    "t_near": duration_log10_days("6 months"), "t_far": duration_log10_days(far), "far_delay": far}
            kind = "persona" if far == PERSONA_FAR else "persona_far"
            out.append({"uid": f"{r['uid']}_f:{far}", "kind": kind, "meta": meta, **enc})
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = build(tok)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = defaultdict(int)
    for r in rows:
        counts[r["kind"]] += 1
    print(dict(counts), "max tokens", max(len(r["input_ids"]) for r in rows))


if __name__ == "__main__":
    main()
