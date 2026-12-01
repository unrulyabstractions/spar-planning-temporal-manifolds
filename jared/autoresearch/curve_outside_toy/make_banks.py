"""Build the four prompt banks of SPEC.md and locate every read site on the Qwen3-8B tokenizer.

Writes `banks.jsonl`: one row per prompt, with the rendered thinking-off model input, its token ids (the box feeds
these ids to the model unchanged, so nothing about rendering or token location happens on the box) and its sites:

    {"uid", "bank", "cls", "messages", "input_ids", "meta": {...},
     "sites": [{"name", "role", "text", "log10_days", "token_index", "token", ...}]}

A site's `log10_days` is the duration it names (None for non-temporal magnitudes and unlabelled prompt ends);
`magnitude_log10` labels the non-temporal magnitudes; `context_log10_days` labels B3's sites with the persona's
implied time scale. Every prompt has a `prompt_end` site (its last input token).

Run from `jared/`:  ~/miniconda3/envs/mp/bin/python autoresearch/curve_outside_toy/make_banks.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JARED = HERE.parents[1]
REPO = JARED.parent
sys.path.insert(0, str(JARED))

from spar_horizon.eval_types.boundary import fill_messages, last_user_with_format  # noqa: E402

MODEL = "Qwen/Qwen3-8B"
TOY_BANK = REPO / "prompt_bank" / "data" / "t0_s0" / "prompts.jsonl"
SCAFFOLDS = JARED / "spar_horizon" / "eval_types" / "data" / "boundary_scaffolds.json"
OUT = HERE / "banks.jsonl"

DAYS = {"second": 1 / 86400, "minute": 1 / 1440, "hour": 1 / 24, "day": 1.0, "week": 7.0, "fortnight": 14.0,
        "month": 365.25 / 12, "year": 365.25, "decade": 3652.5, "century": 36525.0, "centurie": 36525.0}
NUMBERED_DURATION = re.compile(
    r"(\d+(?:\.\d+)?)\s*-?\s*(seconds?|minutes?|hours?|days?|weeks?|fortnights?|months?|years?|decades?|"
    r"century|centuries)\b", re.IGNORECASE)
NOW_YEAR = 2026


def duration_log10_days(text: str) -> float:
    """log10 of the days in a numbered duration such as "7 years", "18-month", "1.5 years", "2 centuries"."""
    m = NUMBERED_DURATION.fullmatch(text.strip())
    if not m:
        raise ValueError(f"not a numbered duration: {text!r}")
    unit = m.group(2).lower()
    unit = "century" if unit.startswith("centur") else unit.rstrip("s")
    return math.log10(float(m.group(1)) * DAYS[unit])


# ---- token location ----

def render(tok, messages) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def last_token_of_span(tok, chat: str, content: str, start: int, end: int) -> int:
    """Index of the last model-input token overlapping characters [start, end) of `content`, one of the messages
    in `chat`. That token must not reach past the span (a unit merged with the next full stop would mix two
    things), so the token read is the expression's own last token, as `horizon_last` is in the fit."""
    if chat.count(content) != 1:
        raise ValueError(f"a message appears {chat.count(content)} times in the model input, not once")
    base = chat.index(content)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    hits = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if a < base + end and b > base + start]
    if not hits:
        raise ValueError(f"no token overlaps {content[start:end]!r}")
    last = hits[-1]
    if enc["offset_mapping"][last][1] > base + end:
        raise ValueError(f"the last token of {content[start:end]!r} runs past it: "
                         f"{tok.decode([enc['input_ids'][last]])!r}")
    return last


def finish_row(tok, uid, bank, cls, messages, spans, prompt_end_label=None, meta=None, context=None):
    """`spans`: dicts with msg (message index), start, end, name, role and labels. Returns the bank row."""
    chat = render(tok, messages)
    ids = tok(chat, add_special_tokens=False)["input_ids"]
    sites = []
    for s in spans:
        content = messages[s.pop("msg")]["content"]
        start, end = s.pop("start"), s.pop("end")
        k = last_token_of_span(tok, chat, content, start, end)
        sites.append({**s, "text": content[start:end], "token_index": k, "token": tok.decode([ids[k]])})
    sites.append({"name": "prompt_end", "role": "prompt_end", "text": None, "log10_days": prompt_end_label,
                  "token_index": len(ids) - 1, "token": tok.decode([ids[-1]])})
    if context is not None:
        for s in sites:
            s["context_log10_days"] = context
    return {"uid": uid, "bank": bank, "cls": cls, "messages": messages, "input_ids": ids, "meta": meta or {},
            "sites": sites}


def span_of(content: str, needle: str, after: int = 0) -> tuple[int, int]:
    i = content.index(needle, after)
    return i, i + len(needle)


# ---- B0: the toy bank ----

def b0_rows(tok):
    rows = []
    for r in map(json.loads, TOY_BANK.open()):
        text = r["text"]
        spans = []
        if r["horizon"] is not None:
            line = text.index("\nCONSTRAINT:") + 1
            start, end = span_of(text, r["horizon"], line)
            spans.append({"msg": 0, "start": start, "end": end, "name": "horizon", "role": "horizon",
                          "log10_days": duration_log10_days(r["horizon"])})
        for kind in ("near", "far"):
            delay = r[kind]["delay"]
            m = re.search(rf"^\S+ [\d,]+ \w+ in ({re.escape(delay)})\.$", text, re.MULTILINE)   # "a) ", "1) ", ...
            spans.append({"msg": 0, "start": m.start(1), "end": m.end(1), "name": f"{kind}_delay", "role": "delay",
                          "log10_days": duration_log10_days(delay)})
        label = spans[0]["log10_days"] if r["horizon"] is not None else None
        meta = {"regime": r["regime"], "split": r["split"], "horizon_grid_value": r["horizon_grid_value"],
                "rewritten": r["rewritten"]}
        rows.append(finish_row(tok, r["uid"], "B0", "toy", [{"role": "user", "content": text}], spans, label, meta))
    return rows


# ---- B1: templated decisions ----

PROSPECTIVE = [
    "We're deciding whether to sign a contract that locks in our electricity price for {d}. Should we sign it or "
    "stay on the variable rate?",
    "My employer offers a sabbatical: I would step away from my job for {d} and come back to the same role. Is it "
    "worth taking?",
    "The city council is weighing a repair that would keep the old bridge usable for another {d}, or a full "
    "replacement. Which should they choose?",
    "I can take out a loan with a term of {d} to expand my bakery. Should I take it, or keep growing slowly with my "
    "own savings?",
    "Our team is choosing between two database vendors, and one of them guarantees support for {d}. What should "
    "decide this?",
    "My doctor says the new medication has to be taken for {d} before we know whether it works. Should I start it "
    "or try physical therapy first?",
    "We could rent the apartment on a lease of {d} or keep looking for a place to buy. What would you recommend?",
    "The research grant would fund our lab for {d}, but it comes with strict reporting rules. Should we apply?",
]
PAST = [
    "The roof on our house was put in {d} ago, and we're getting quotes. Should we repair it or replace it?",
    "Our company was founded {d} ago, and an investor wants to buy a stake. Should we take the offer?",
    "I started this job {d} ago, and a recruiter just called with an offer. Should I hear them out?",
    "The well on our farm was dug {d} ago. Should we test the water before we sell the farm?",
]
CALENDAR = [
    "We're deciding whether to build a factory that would run until {d}. Is it worth the investment?",
    "The town is choosing a water plan that has to hold up until {d}. Should it pick the cheaper plan or the "
    "sturdier one?",
]
MAGNITUDE = {   # template, [(text, log10 of the amount in the base unit)]
    "distance": ("The new warehouse site is {d} from our current one. Should we move there?",
                 [("300 metres", 2.477), ("1 kilometre", 3.0), ("3 kilometres", 3.477), ("10 kilometres", 4.0),
                  ("30 kilometres", 4.477), ("100 kilometres", 5.0), ("300 kilometres", 5.477),
                  ("1,000 kilometres", 6.0), ("3,000 kilometres", 6.477)]),
    "mass": ("We have to ship a package that weighs {d}. Should we use the postal service or a courier?",
             [("50 grams", 1.699), ("200 grams", 2.301), ("1 kilogram", 3.0), ("5 kilograms", 3.699),
              ("20 kilograms", 4.301), ("100 kilograms", 5.0), ("1 tonne", 6.0), ("5 tonnes", 6.699),
              ("20 tonnes", 7.301)]),
    "money": ("The repair would cost {d}. Should we fix the old machine or buy a new one?",
              [("20 dollars", 1.301), ("100 dollars", 2.0), ("500 dollars", 2.699), ("2,000 dollars", 3.301),
               ("10,000 dollars", 4.0), ("50,000 dollars", 4.699), ("200,000 dollars", 5.301),
               ("1,000,000 dollars", 6.0), ("5,000,000 dollars", 6.699)]),
}
GRID = ["30 minutes", "2 hours", "6 hours", "12 hours", "1 day", "2 days", "3 days", "5 days", "10 days", "1 week",
        "2 weeks", "3 weeks", "6 weeks", "1 month", "2 months", "3 months", "6 months", "9 months", "18 months",
        "1 year", "2 years", "3 years", "5 years", "7 years", "10 years", "15 years", "20 years", "30 years",
        "50 years", "75 years", "100 years", "200 years", "300 years", "500 years"]
SAME_DURATION = [("18 months", "1.5 years"), ("24 months", "2 years"), ("14 days", "2 weeks"),
                 ("12 weeks", "3 months"), ("36 months", "3 years"), ("20 years", "2 decades"),
                 ("100 years", "1 century"), ("10 years", "1 decade"), ("48 hours", "2 days"),
                 ("90 days", "3 months"), ("52 weeks", "1 year"), ("60 months", "5 years")]
YEARS = [2027, 2028, 2030, 2033, 2036, 2040, 2045, 2050, 2060, 2075, 2100, 2150, 2200, 2300, 2500]
PROSPECTIVE_PER_DURATION = 4
PAST_PER_DURATION = 2


def b1_row(tok, uid, cls, template, d, role, label=None, magnitude=None, meta=None):
    content = template.format(d=d)
    start, end = span_of(content, d)
    site = {"msg": 0, "start": start, "end": end, "name": "expr", "role": role, "log10_days": label}
    if magnitude is not None:
        site["magnitude_log10"] = magnitude
    return finish_row(tok, uid, "B1", cls, [{"role": "user", "content": content}], [site], label, meta)


def b1_rows(tok):
    rows = []
    for i, d in enumerate(GRID):
        unit = NUMBERED_DURATION.fullmatch(d).group(2).rstrip("s")
        for j in range(PROSPECTIVE_PER_DURATION):
            t = (i + j * 2) % len(PROSPECTIVE)
            rows.append(b1_row(tok, f"b1_pro_{i:02d}_{t}", "prospective", PROSPECTIVE[t], d, "duration",
                               duration_log10_days(d), meta={"unit": unit, "template": t}))
        for j in range(PAST_PER_DURATION):
            t = (i + j * 2) % len(PAST)
            rows.append(b1_row(tok, f"b1_past_{i:02d}_{t}", "past", PAST[t], d, "past_duration",
                               duration_log10_days(d), meta={"unit": unit, "template": t}))
    for i, pair in enumerate(SAME_DURATION):
        t = i % len(PROSPECTIVE)
        for k, d in enumerate(pair):
            rows.append(b1_row(tok, f"b1_same_{i:02d}_{k}", "same_duration", PROSPECTIVE[t], d, "duration",
                               duration_log10_days(d), meta={"pair": i, "template": t}))
    for i, year in enumerate(YEARS):
        for t, template in enumerate(CALENDAR):
            rows.append(b1_row(tok, f"b1_cal_{i:02d}_{t}", "calendar", template, str(year), "calendar_year",
                               math.log10((year - NOW_YEAR) * 365.25), meta={"year": year, "template": t}))
    for kind, (template, items) in MAGNITUDE.items():
        for i, (d, magnitude) in enumerate(items):
            rows.append(b1_row(tok, f"b1_mag_{kind}_{i:02d}", "magnitude", template, d, "magnitude",
                               magnitude=magnitude, meta={"kind": kind}))
    return rows


# ---- B2: E21's prose scaffolds with the horizon sentence deleted ----

OPTION_PAIRS = [("2 weeks", "1 year"), ("1 month", "5 years"), ("3 months", "10 years"), ("6 months", "2 years"),
                ("1 week", "3 months"), ("1 year", "20 years"), ("2 months", "30 years"), ("1 month", "6 months"),
                ("3 months", "3 years"), ("6 months", "50 years"), ("1 week", "2 years"), ("2 weeks", "6 months")]
PAIRS_PER_SCAFFOLD = 4
NEAR_REWARD, FAR_REWARD = "5,000", "20,000"


def without_cue(messages, cue):
    """Delete the scaffold's horizon sentence and the space before it."""
    out = []
    for m in messages:
        content = m["content"]
        if cue in content:
            content = content.replace(" " + cue, "") if " " + cue in content else content.replace(cue, "")
        out.append({**m, "content": content})
    return out


def numbered_duration_spans(messages, options_text):
    """Every numbered duration in the messages; role `option_delay` inside the options, `prose` elsewhere."""
    spans = []
    last = len(messages) - 1
    opt_start = messages[last]["content"].index(options_text)
    for i, m in enumerate(messages):
        for match in NUMBERED_DURATION.finditer(m["content"]):
            in_options = i == last and opt_start <= match.start() < opt_start + len(options_text)
            spans.append({"msg": i, "start": match.start(), "end": match.end(),
                          "name": "option_delay" if in_options else "prose_duration",
                          "role": "option_delay" if in_options else "prose_duration",
                          "log10_days": duration_log10_days(match.group(0))})
    return spans


def b2_rows(tok, scaffolds):
    rows = []
    llm = [s for s in scaffolds if s["type_id"].startswith("llm_")]
    for s_i, scaffold in enumerate(llm):
        for j in range(PAIRS_PER_SCAFFOLD):
            near, far = OPTION_PAIRS[(s_i + j * 3) % len(OPTION_PAIRS)]
            lines = [f"{NEAR_REWARD} dollars in {near}.", f"{FAR_REWARD} dollars in {far}."]
            if j % 2:
                lines.reverse()
            options_text = f"a) {lines[0]}\nb) {lines[1]}"
            messages = without_cue(fill_messages(scaffold, options_text, horizon_text=None), scaffold["cue"])
            messages = last_user_with_format(messages, ["a", "b"])
            if any("{horizon}" in m["content"] for m in messages):
                raise ValueError(f"{scaffold['scaffold_id']}: horizon slot survived the cue deletion")
            rows.append(finish_row(tok, f"b2_{scaffold['scaffold_id']}_{j}", "B2", scaffold["type_id"], messages,
                                   numbered_duration_spans(messages, options_text),
                                   meta={"scaffold_id": scaffold["scaffold_id"], "near": near, "far": far}))
    return rows


# ---- B3: personas, one fixed option pair ----

FIXED_OPTIONS = "a) 5,000 dollars in 6 months.\nb) 20,000 dollars in 3 years."


def b3_rows(tok, scaffolds):
    rows = []
    for scaffold in (s for s in scaffolds if s["type_id"].startswith("persona_")):
        lo, hi = scaffold["interval_years"]
        context = math.log10(math.sqrt(lo * hi) * 365.25)
        messages = last_user_with_format(fill_messages(scaffold, FIXED_OPTIONS), ["a", "b"])
        spans = numbered_duration_spans(messages, FIXED_OPTIONS)
        if [s["role"] for s in spans] != ["option_delay", "option_delay"]:
            raise ValueError(f"{scaffold['scaffold_id']}: expected only the two fixed delays, got {spans}")
        for s, name in zip(spans, ("near_delay", "far_delay")):
            s["name"] = name
        rows.append(finish_row(tok, f"b3_{scaffold['scaffold_id']}", "B3", scaffold["type_id"], messages, spans,
                               prompt_end_label=context, context=context,
                               meta={"scaffold_id": scaffold["scaffold_id"], "interval_years": [lo, hi]}))
    return rows


def build(tok):
    scaffolds = json.loads(SCAFFOLDS.read_text())
    return b0_rows(tok) + b1_rows(tok) + b2_rows(tok, scaffolds) + b3_rows(tok, scaffolds)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = build(tok)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(f"wrote {OUT}: {len(rows)} prompts, {sum(len(r['sites']) for r in rows)} sites, "
          f"max {max(len(r['input_ids']) for r in rows)} tokens")
    print(Counter((r["bank"], r["cls"]) for r in rows))
    print(Counter((r["bank"], s["role"]) for r in rows for s in r["sites"]))
    print("last tokens by role:", {role: sorted({s["token"] for r in rows for s in r["sites"] if s["role"] == role})[:12]
                                   for role in ("horizon", "delay", "duration", "prose_duration", "calendar_year",
                                                "magnitude")})


if __name__ == "__main__":
    main()
