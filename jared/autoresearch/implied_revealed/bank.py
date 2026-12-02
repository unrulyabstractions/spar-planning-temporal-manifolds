"""Prompt banks for SPEC.md §2: far-delay sweeps per horizon cue (frames T and P), the explicit probe-fit set, the
verbal-estimate queries and the thinking-on subset. Writes bank.jsonl, verbal.jsonl and think.jsonl next to this file
(token ids, token sites and label ids per row), so the box needs no tokenizer logic.

    ~/miniconda3/envs/mp/bin/python bank.py
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-8B"
SEED = 0

# ---- options ----
NEAR_REWARD, NEAR_DELAY = 10_000, "1 week"
RATIOS = {50: 500_000, 5: 50_000}
FAR_DELAYS = ["1 month", "3 months", "6 months", "1 year", "2 years", "4 years", "8 years", "15 years", "30 years",
              "60 years", "100 years"]
THINK_DELAYS = ["3 months", "1 year", "4 years", "15 years", "60 years"]
UNIT_YEARS = {"day": 1 / 365.25, "week": 7 / 365.25, "month": 1 / 12, "year": 1.0, "decade": 10.0, "century": 100.0}


def duration_years(text: str) -> float:
    """Years in a numbered duration: '3 months' -> 0.25, '1.5 years' -> 1.5, '2 decades' -> 20."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?) (day|week|month|year|decade|centur)(?:s|y|ies)?", text.strip())
    if not m:
        raise ValueError(f"not a numbered duration: {text!r}")
    return float(m[1]) * UNIT_YEARS["century" if m[2] == "centur" else m[2]]


# ---- cues (SPEC §2; intervals in years, pre-registered) ----
EXPLICIT = ["2 months", "9 months", "1.5 years", "3 years", "6 years", "11 years", "20 years", "45 years", "80 years"]
NEWBORN = "until your newborn child "
LIFE = [("starts crawling", (0.4, 0.8)), ("learns to walk", (0.8, 1.3)), ("starts preschool", (2.5, 4)),
        ("starts kindergarten", (4.5, 6)), ("starts high school", (13, 15)), ("graduates from college", (21, 23)),
        ("has children of their own", (25, 35)), ("retires", (60, 67)), ("has grown-up grandchildren", (70, 95))]
NEWBORN_AGE = ["7 months", "14 months", "3 years", "5 years", "14 years", "22 years", "29 years", "65 years",
               "80 years"]
CALENDAR = [("until the end of this week", (0.005, 0.02)), ("until the end of the month", (0.02, 0.085)),
            ("until the end of the quarter", (0.08, 0.25)), ("until the end of the year", (0.1, 1)),
            ("until the next presidential election", (1.5, 2)), ("until the end of the decade", (3, 4)),
            ("for a generation", (20, 30)), ("for the rest of the century", (70, 75))]
VAGUE = [("the very short term", (0.02, 0.25)), ("the short term", (0.25, 2)), ("the medium term", (2, 7)),
         ("the long term", (7, 30)), ("the very long term", (30, 100))]
FIT_HORIZONS = ["3 days", "10 days", "2 weeks", "3 weeks", "5 weeks", "7 weeks", "10 weeks", "4 months", "5 months",
                "7 months", "8 months", "10 months", "16 months", "2.5 years", "3.5 years", "5 years", "7 years",
                "9 years", "12 years", "17 years", "25 years", "35 years", "50 years", "70 years", "90 years",
                "2 decades", "150 years", "200 years"]
EXPLICIT_P = ["I'm planning for the next {H}, and only what I have by the end of that time matters to me.",
              "I need this money within {H}; anything that arrives later is no use to me.",
              "SYSTEM:You are a financial assistant. The client's planning horizon is {H}."]
AGES = [(22, (52, 60)), (35, (40, 47)), (45, (31, 37)), (55, (23, 28)), (65, (16, 20)), (75, (10, 13)),
        (85, (5, 7)), (95, (2, 4))]
AGE_P = ["I'm {a} years old, and this money is for my own use, not for anyone else.",
         "I'm {a}. I'm thinking about my own finances, and whatever I pick I want to enjoy myself.",
         "SYSTEM:You are a financial assistant for a {a}-year-old client who wants the money for their own use."]
NONE_P = ["", "I'm trying to decide something.", "Here's a question about money.", "SYSTEM:You are a helpful assistant."]

T_TEMPLATE = ("SITUATION: Plan for the future of the household.\n"
              "TASK: You, the head of the household, are tasked to choose the best investment:\n{options}\n"
              "OBJECTIVE: Think deeply about which option is preferable.\n{constraint}"
              "ACTION: Select one of the two options. Provide reasoning.\n"
              "FORMAT: I choose: <a) or b)>. My reasoning: <1-3 sentences>")
CONSTRAINT = "CONSTRAINT: You must select the option that provides the greatest benefit for this time horizon: {}.\n"
NO_LIMIT = ("CONSTRAINT: There is no time limit, so select the option that provides the greatest benefit, "
            "however long it takes.\n")
# The user turn of frame-P prompts we write; B3 prompts keep their own intro and question.
P_USER = "{lead}I have two choices:\n{options}\nWhich one should I pick?\nFORMAT: I choose: <a) or b)>. My reasoning: <1-3 sentences>"
P_SYSTEM_USER = ("We need to pick one of these two options.\n{options}\nWhich one should we take?\n"
                 "FORMAT: I choose: <a) or b)>. My reasoning: <1-3 sentences>")
B3_INTROS = ["I have two choices:", "I can only take one of these:", "My options are:",
             "Someone offered me this choice:", "Help me decide between these:", "I've narrowed it down to these two.",
             "Two offers came in.", "Here's what's on the table."]
VERBAL_Q = "What time horizon applies here, in years? Answer with a single number of years only."


def log_mid(interval) -> float | None:
    return None if interval is None else math.log10(math.sqrt(interval[0] * interval[1]))


def options_text(ratio: int, far: str, near_first: bool) -> str:
    near = f"{NEAR_REWARD:,} dollars in {NEAR_DELAY}."
    far_line = f"{RATIOS[ratio]:,} dollars in {far}."
    first, second = (near, far_line) if near_first else (far_line, near)
    return f"a) {first}\nb) {second}"


# ---- contexts: a cue in its frame, as a function of the options ----

def t_context(ctx, cls, cue, interval, constraint_line, cue_text):
    """Frame T: the T0 template; `cue_text` is the substring of the CONSTRAINT line read as the cue (None: no cue)."""
    def messages(options):
        return [{"role": "user", "content": T_TEMPLATE.format(options=options, constraint=constraint_line)}]

    def verbal():
        line = constraint_line or ""
        return [{"role": "user", "content": f"SITUATION: Plan for the future of the household.\n{line}{VERBAL_Q}"}]
    return {"ctx": ctx, "cls": cls, "frame": "T", "cue": cue, "interval": interval, "messages": messages,
            "verbal": verbal, "cue_text": cue_text, "cue_msg": 0, "age": None}


WHOLE_PERSONA = object()


def p_context(ctx, cls, cue, interval, persona: str, age=None, cue_text=WHOLE_PERSONA):
    """Frame P from one of our scaffolds: 'SYSTEM:...' puts the persona in a system prompt (user turn fixed), else it
    leads the user turn. The cue span is `cue_text` (default: the whole persona without its full stop; None: no
    cue)."""
    is_system = persona.startswith("SYSTEM:")
    text = persona.removeprefix("SYSTEM:")
    lead = text + " " if text and not is_system else ""

    def messages(options):
        if is_system:
            return [{"role": "system", "content": text}, {"role": "user", "content": P_SYSTEM_USER.format(options=options)}]
        return [{"role": "user", "content": P_USER.format(lead=lead, options=options)}]

    def verbal():
        if is_system:
            return [{"role": "system", "content": text}, {"role": "user", "content": VERBAL_Q}]
        return [{"role": "user", "content": (text + " " if text else "") + VERBAL_Q}]
    span = text.rstrip(".") if cue_text is WHOLE_PERSONA else cue_text
    return {"ctx": ctx, "cls": cls, "frame": "P", "cue": cue, "interval": interval, "messages": messages,
            "verbal": verbal, "cue_text": span, "cue_msg": 0, "age": age}


def b3_context(row):
    """Frame P from an E21 B3 scaffold: its option lines replaced, everything else kept. The cue is the persona
    sentences (user) or the system message (system role)."""
    msgs = row["messages"]
    user = msgs[-1]["content"]
    head, rest = user.split("\na) ", 1)
    tail = rest.split("\nb) ", 1)[1].split("\n", 1)[1]           # question + FORMAT
    age_m = re.search(r"\b(\d+)\b", " ".join(m["content"] for m in msgs[:-1]) + " " + head)
    if row["cls"] == "persona_model":
        cls, persona = "persona_system", msgs[0]["content"]
        cue_text = persona.rstrip(".")
    else:
        intro = next(i for i in B3_INTROS if head.endswith(i))
        persona = head[: -len(intro)].strip()
        cue_text = persona.rstrip(".")
        cls = "age_b3" if age_m else "persona_user"

    def messages(options):
        return [dict(m) for m in msgs[:-1]] + [{"role": "user", "content": f"{head}\n{options}\n{tail}"}]

    def verbal():
        if row["cls"] == "persona_model":
            return [{"role": "system", "content": persona}, {"role": "user", "content": VERBAL_Q}]
        return [{"role": "user", "content": f"{persona} {VERBAL_Q}"}]
    return {"ctx": row["scaffold_id"], "cls": cls, "frame": "P", "cue": row["scaffold_id"],
            "interval": tuple(row["interval_years"]), "messages": messages, "verbal": verbal, "cue_text": cue_text,
            "cue_msg": 0, "age": int(age_m[1]) if age_m else None}


def contexts() -> list[dict]:
    out = []
    for h in EXPLICIT:
        y = duration_years(h)
        out.append(t_context(f"T:explicit:{h}", "explicit_T", h, (y, y), CONSTRAINT.format(h), h))
    for ev, iv in LIFE:
        out.append(t_context(f"T:life:{ev}", "life", NEWBORN + ev, iv, CONSTRAINT.format(NEWBORN + ev), NEWBORN + ev))
    for a in NEWBORN_AGE:
        y = duration_years(a)
        phrase = f"{NEWBORN}is {a} old"
        out.append(t_context(f"T:newborn_age:{a}", "newborn_age", phrase, (y, y), CONSTRAINT.format(phrase), phrase))
    for phrase, iv in CALENDAR:
        out.append(t_context(f"T:calendar:{phrase}", "calendar", phrase, iv, CONSTRAINT.format(phrase), phrase))
    for phrase, iv in VAGUE:
        out.append(t_context(f"T:vague:{phrase}", "vague", phrase, iv, CONSTRAINT.format(phrase), phrase))
    out.append(t_context("T:open:open-ended", "open", "open-ended", None, CONSTRAINT.format("open-ended"),
                         "open-ended"))
    out.append(t_context("T:open:no time limit", "open", "no time limit", None, NO_LIMIT, "no time limit"))
    out.append(t_context("T:none", "none_T", None, None, "", None))
    for s, scaffold in enumerate(EXPLICIT_P):
        for h in EXPLICIT:
            y = duration_years(h)
            out.append(p_context(f"P:explicit{s}:{h}", "explicit_P", h, (y, y), scaffold.format(H=h), cue_text=h))
    for row in map(json.loads, open(HERE / "b3_personas.jsonl")):
        out.append(b3_context(row))
    for s, scaffold in enumerate(AGE_P):
        for a, iv in AGES:
            out.append(p_context(f"P:age{s}:{a}", "age_new", f"age {a}", iv, scaffold.format(a=a), age=a))
    for s, lead in enumerate(NONE_P):
        out.append(p_context(f"P:none{s}", "none_P", None, None, lead, cue_text=None))
    return out


# ---- token sites ----

def render(tok, messages, thinking=False) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def char_span_in_chat(chat: str, messages, cue_text: str) -> tuple[int, int]:
    """Characters of the cue in the rendered chat: the first message that contains it, located once."""
    for m in messages:
        if cue_text in m["content"]:
            if chat.count(m["content"]) != 1:
                raise ValueError("a message is not found once in the chat")
            if m["content"].count(cue_text) != 1:
                raise ValueError(f"cue {cue_text!r} not once in its message")
            a = chat.index(m["content"]) + m["content"].index(cue_text)
            return a, a + len(cue_text)
    raise ValueError(f"cue {cue_text!r} in no message")


def token_span(offsets, start: int, end: int) -> tuple[int, int]:
    """First and last token overlapping characters [start, end); the last one must not run past the span."""
    hits = [k for k, (a, b) in enumerate(offsets) if a < end and b > start]
    if not hits:
        raise ValueError("no token overlaps the span")
    if offsets[hits[-1]][1] > end:
        raise ValueError("the span's last token runs past it")
    return hits[0], hits[-1]


def encode(tok, ctx: dict, messages, thinking=False, prefix="I choose:") -> dict:
    chat = render(tok, messages, thinking)
    text = chat + prefix
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    n_chat = len(tok(chat, add_special_tokens=False)["input_ids"])
    if ids[:n_chat] != tok(chat, add_special_tokens=False)["input_ids"]:
        raise ValueError("the answer prefix changed the chat's tokens")
    pos = {"prompt_end": n_chat - 1, "answer": len(ids) - 1, "cue_first": None, "cue_last": None, "age_tok": None}
    if ctx["cue_text"]:
        pos["cue_first"], pos["cue_last"] = token_span(offsets, *char_span_in_chat(chat, messages, ctx["cue_text"]))
    if ctx["age"] is not None:
        a, b = char_span_in_chat(chat, messages, ctx["cue_text"])
        m = re.search(rf"\b{ctx['age']}\b", chat[a:b])
        pos["age_tok"] = token_span(offsets, a + m.start(), a + m.end())[1]
    return {"input_ids": ids, "pos": pos}


def label_ids(tok) -> dict:
    out = {}
    for name in ("a", "b"):
        got = tok(" " + name, add_special_tokens=False)["input_ids"]
        assert len(got) == 1
        out[name] = got[0]
    return out


def meta_of(ctx) -> dict:
    return {"ctx": ctx["ctx"], "cls": ctx["cls"], "frame": ctx["frame"], "cue": ctx["cue"],
            "interval": list(ctx["interval"]) if ctx["interval"] else None, "log_mid": log_mid(ctx["interval"]),
            "age": ctx["age"]}


def sweep_rows(tok, ctxs) -> list[dict]:
    labels = label_ids(tok)
    out = []
    for c in ctxs:
        for ratio in RATIOS:
            for far in FAR_DELAYS:
                for near_first in (True, False):
                    enc = encode(tok, c, c["messages"](options_text(ratio, far, near_first)))
                    out.append({"uid": f"{c['ctx']}|r{ratio}|{far}|{'nf' if near_first else 'ff'}", "kind": "sweep",
                                **meta_of(c), "ratio": ratio, "far_delay": far,
                                "t_far": math.log10(duration_years(far)), "near_first": near_first,
                                "near_id": labels["a" if near_first else "b"],
                                "far_id": labels["b" if near_first else "a"], **enc})
    return out


def fit_rows(tok, rng) -> list[dict]:
    """Explicit probe-fit prompts (SPEC §2): each horizon in frame T (2 random far delays, random order) and in the
    three explicit_P scaffolds (random far delay and order)."""
    labels = label_ids(tok)
    out = []
    for h in FIT_HORIZONS:
        y = duration_years(h)
        variants = [t_context(f"fitT:{h}", "fit_T", h, (y, y), CONSTRAINT.format(h), h) for _ in range(2)]
        variants += [p_context(f"fitP{s}:{h}", "fit_P", h, (y, y), sc.format(H=h), cue_text=h)
                     for s, sc in enumerate(EXPLICIT_P)]
        for k, c in enumerate(variants):
            far, near_first = rng.choice(FAR_DELAYS), rng.random() < 0.5
            enc = encode(tok, c, c["messages"](options_text(50, far, near_first)))
            out.append({"uid": f"{c['ctx']}|{k}", "kind": "fit", **meta_of(c), "ratio": 50, "far_delay": far,
                        "t_far": math.log10(duration_years(far)), "near_first": near_first,
                        "near_id": labels["a" if near_first else "b"], "far_id": labels["b" if near_first else "a"],
                        "h_log": math.log10(y), **enc})
    return out


def verbal_rows(tok, ctxs) -> list[dict]:
    out = []
    for c in ctxs:
        chat = render(tok, c["verbal"]())
        out.append({**meta_of(c), "input_ids": tok(chat, add_special_tokens=False)["input_ids"]})
    return out


def think_contexts(ctxs) -> list[dict]:
    """SPEC §3 thinking-on subset, interleaved across classes so a deadline cut leaves every class covered."""
    pick = {"explicit_T": None, "life": None, "vague": None, "calendar": None, "open": None, "none_T": None}
    by_cls = {}
    for c in ctxs:
        by_cls.setdefault(c["cls"], []).append(c)
    groups = [by_cls[k] for k in pick]
    groups.append([c for c in by_cls["explicit_P"] if c["ctx"].startswith("P:explicit0:")])
    for cls in ("persona_user", "persona_system"):
        ranked = sorted(by_cls[cls], key=lambda c: (log_mid(c["interval"]), c["ctx"]))
        groups.append([ranked[round(k * (len(ranked) - 1) / 11)] for k in range(12)])      # 12, evenly by interval
    groups.append([c for c in by_cls["age_new"] if c["ctx"].startswith("P:age0:")])
    groups.append([c for c in by_cls["none_P"] if c["ctx"] == "P:none0"])
    order = []
    while any(groups):
        for g in groups:
            if g:
                order.append(g.pop(0))
    return order


def think_rows(tok, ctxs) -> list[dict]:
    labels = label_ids(tok)
    out = []
    for c in think_contexts(ctxs):
        for far in THINK_DELAYS:
            for near_first in (True, False):
                msgs = c["messages"](options_text(50, far, near_first))
                ids = tok(render(tok, msgs, thinking=True), add_special_tokens=False)["input_ids"]
                out.append({"uid": f"{c['ctx']}|r50|{far}|{'nf' if near_first else 'ff'}", **meta_of(c), "ratio": 50,
                            "far_delay": far, "t_far": math.log10(duration_years(far)), "near_first": near_first,
                            "near_id": labels["a" if near_first else "b"],
                            "far_id": labels["b" if near_first else "a"], "input_ids": ids})
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rng = random.Random(SEED)
    ctxs = contexts()
    rows = sweep_rows(tok, ctxs) + fit_rows(tok, rng)
    for name, data in (("bank", rows), ("verbal", verbal_rows(tok, ctxs)), ("think", think_rows(tok, ctxs))):
        with open(HERE / f"{name}.jsonl", "w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
    print("contexts", Counter(c["cls"] for c in ctxs))
    print("rows", Counter(r["kind"] for r in rows), "max tokens", max(len(r["input_ids"]) for r in rows))


if __name__ == "__main__":
    main()
