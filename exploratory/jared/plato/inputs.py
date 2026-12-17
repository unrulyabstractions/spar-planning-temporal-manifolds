"""What goes into each model: the horizon prompt sets, the anchors for the key, and their token positions.

Horizon sets (PlatoKeySpec.md §3), thinking off, assistant turn prefilled with "I choose:" so the next token is the label:
  S   the full bank (seed 0, 500 records), the records with a stated horizon
  N   every third S record with the horizon line removed
  I   the implied bank (implied rows, explicit twins, null twins, vague)
  SD  donors for the B1 swap: every second S record with its horizon replaced by a long one (if its own is below
      the S median) or a short one (otherwise)

Positions per prompt: `key` = last token of the horizon phrase (-1 when there is none), `tail` = first token after the
user's text (the template suffix starts there), `last` = the final ':' of the prefill.

Anchors (no horizon content): `facts` = CounterFact prompts, state at the last subject token (as in the post);
`text` = wikitext paragraphs, state at word ends, which every tokenizer here splits on. Both are raw text, no chat
template.
"""

import json
import math
import random
import re
import zlib
from pathlib import Path

import numpy as np

from spar_horizon.full_bank import build_full_prompts, render_variant
from spar_horizon.implied_bank import build_implied_prompts

DATA = Path(__file__).parent / "data"
PREFILL = "I choose:"
LONG_DONOR, SHORT_DONOR = "100 years", "1 day"
TEXT_WORDS = 48
TEXT_ANCHORS_PER_PARAGRAPH = 4


def _item(item_set, rec, user, phrase, log_h, **extra):
    return {"set": item_set, "id": f"{item_set}:{rec['sample_uid']}", "user": user, "phrase": phrase,
            "log_h": log_h, "near_label": rec["near_label"], "regime": rec["regime"], **extra}


def horizon_items():
    """All horizon-set items, in a fixed order. S, N and SD come from the same records."""
    stated = [r for r in build_full_prompts(seed=0, n=500) if r["horizon"] is not None]
    items = [_item("S", r, r["prompt"], r["horizon_text"], math.log10(r["horizon"])) for r in stated]
    for r in stated[::3]:
        items.append(_item("N", r, render_variant({**r, "horizon_text": None}), None, None))
    median = float(np.median([math.log10(r["horizon"]) for r in stated]))
    for r in stated[::2]:
        long_donor = math.log10(r["horizon"]) < median
        donor_text = LONG_DONOR if long_donor else SHORT_DONOR
        items.append(_item("SD", r, render_variant({**r, "horizon_text": donor_text}), donor_text, None,
                           recipient=f"S:{r['sample_uid']}", donor_sign=1 if long_donor else -1))
    for r in build_implied_prompts(seed=0):
        items.append(_item("I", r, r["prompt"], r["horizon_text"], r["log_h"], rendering=r["rendering"],
                           family=r["family"]))
    return items


def chat_text(tok, user):
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return text + PREFILL


def _last_token_before(offsets, end_char):
    """Index of the last token that starts before `end_char`."""
    return max(i for i, (start, _) in enumerate(offsets) if start < end_char)


def encode_item(tok, item):
    """Token ids of the chat-templated prompt and the item's positions. The template carries the special tokens."""
    text = chat_text(tok, item["user"])
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    user_end = text.index(item["user"]) + len(item["user"])
    key = -1
    if item["phrase"] is not None:
        phrase_end = text.rindex(item["phrase"], 0, user_end) + len(item["phrase"])
        key = _last_token_before(offsets, phrase_end)
    tail = next(i for i, (start, _) in enumerate(offsets) if start >= user_end)
    return {"ids": enc["input_ids"], "key": key, "tail": tail, "last": len(enc["input_ids"]) - 1}


def raw_text_ids(tok, text):
    """Ids and character offsets of raw text, led by the tokenizer's BOS if it has one. Gemma 4's tokenizer does not
    add <bos> to plain text, and Gemma without it is off-distribution (2026-12-03: answer median rank 31,785)."""
    enc = tok(text, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids, offsets = [tok.bos_token_id] + ids, [(0, 0)] + offsets
    return ids, offsets


def fact_rows():
    with open(DATA / "counterfact_8k.jsonl") as f:
        return [json.loads(line) for line in f]


def encode_fact(tok, row):
    """Raw-text fact prompt: ids, the last subject token, and the first token of the true answer."""
    text, subject = row["prompt"], row["subject"].strip()
    ids, offsets = raw_text_ids(tok, text)
    subject_end = text.index(subject) + len(subject)
    answer = tok.encode(row["target_true"], add_special_tokens=False)[0]
    return {"ids": ids, "key": _last_token_before(offsets, subject_end), "last": len(ids) - 1, "answer": answer}


def text_rows():
    """Paragraphs cut to TEXT_WORDS words, each with its anchor character offsets (word ends), fixed by seed."""
    rng = random.Random(0)
    rows = []
    with open(DATA / "wikitext2_val_lines.jsonl") as f:
        for line in f:
            words = json.loads(line)["text"].split()[:TEXT_WORDS]
            text = " ".join(words)
            ends = np.cumsum([len(w) + 1 for w in words]) - 1     # character offset just after each word
            chosen = sorted(rng.sample(range(8, len(words)), TEXT_ANCHORS_PER_PARAGRAPH))
            rows.append({"text": text, "ends": [int(ends[i]) for i in chosen]})
    return rows


def encode_text(tok, row):
    """Ids and, per anchor, the token that ends exactly at the word end (-1 if this tokenizer has no such token)."""
    ids, offsets = raw_text_ids(tok, row["text"])
    end_to_token = {end: i for i, (start, end) in enumerate(offsets) if end > start}
    return {"ids": ids, "keys": [end_to_token.get(e, -1) for e in row["ends"]]}


# Chat anchors (2026-12-04, PlatoKeySpec.md §9): the raw-text anchors above sit off the distribution the horizon
# readouts and edits live in (a chat template, the "I choose:" answer slot). These are two-option prompts in the
# horizon prompts' own layout and answer format, about facts and passages instead of time. Content with time or
# planning words is left out, so the key still sees no horizon content.
TIME_WORDS = re.compile(
    r"\b(second|minute|hour|day|week|fortnight|month|year|decade|centur(y|ies)|millenni\w*|annual\w*|daily|weekly|"
    r"monthly|yearly|future|soon|later|long-term|short-term|horizon|deadline|forever|eventually|today|tomorrow|"
    r"yesterday|tonight|retire\w*|invest\w*|plan\w*|saving\w*)s?\b", re.I)
CHAT_FACTS, CHAT_PASSAGES = 1500, 1100
CHAT_WORD_ANCHORS = 4
CHAT_POSITIONS = ("w0", "w1", "w2", "w3", "tail", "last")
ACTION_AND_FORMAT = ("ACTION: Select one of the two options. Provide reasoning.\n"
                     "FORMAT: I choose: <a) or b)>. My reasoning: <1-3 sentences>")


def _word_ends(text, span_start, span_end):
    """Character offsets just after each whitespace-delimited word inside text[span_start:span_end]."""
    return [m.end() for m in re.finditer(r"\S+", text) if span_start <= m.start() and m.end() <= span_end]


def _chat_row(row_id, user, content_spans, rng):
    ends = sorted(e for start, end in content_spans for e in _word_ends(user, start, end))
    return {"id": row_id, "user": user, "ends": sorted(rng.sample(ends, CHAT_WORD_ANCHORS))}


def chat_anchor_rows():
    """Fixed list (seed 0) of chat anchor prompts: CounterFact facts as a two-option completion quiz, then wikitext
    passages with a two-option description question. Each row: id, user text, CHAT_WORD_ANCHORS word ends (character
    offsets in the user text, inside the fact or passage)."""
    rng = random.Random(0)
    facts = [r for r in fact_rows() if not TIME_WORDS.search(r["prompt"] + r["target_true"])
             and len(r["prompt"].split()) >= CHAT_WORD_ANCHORS]
    by_relation = {}
    for r in facts:
        by_relation.setdefault(r["relation_id"], []).append(r)
    rows = []
    for n, r in enumerate(rng.sample(facts, CHAT_FACTS)):
        wrong = rng.choice([o for o in by_relation[r["relation_id"]] if o["target_true"] != r["target_true"]])
        options = [r["target_true"].strip(), wrong["target_true"].strip()]
        rng.shuffle(options)
        statement = f"{r['prompt']} ..."
        head = "SITUATION: A general knowledge quiz.\nTASK: Complete the statement: "
        user = (f"{head}{statement}\na) {options[0]}.\nb) {options[1]}.\n"
                f"OBJECTIVE: Pick the option that makes the statement true.\n{ACTION_AND_FORMAT}")
        rows.append(_chat_row(f"fact{n}", user, [(len(head), len(head) + len(statement))], rng))
    passages = [r["text"] for r in text_rows() if not TIME_WORDS.search(r["text"])][:CHAT_PASSAGES]
    for n, text in enumerate(passages):
        head = "SITUATION: Reading a passage.\nPASSAGE: "
        user = (f"{head}{text}\nTASK: Choose the better description of the passage:\n"
                f"a) It mainly describes a person.\nb) It mainly describes something other than a person.\n"
                f"OBJECTIVE: Pick the more accurate description.\n{ACTION_AND_FORMAT}")
        rows.append(_chat_row(f"passage{n}", user, [(len(head), len(head) + len(text))], rng))
    return rows


def is_train_chat(row_id):
    return zlib.crc32(row_id.encode()) % 5 != 0


def encode_chat_anchor(tok, row):
    """Ids of the chat-templated prompt (with the "I choose:" prefill) and its positions, in CHAT_POSITIONS order:
    the token ending exactly at each word end (-1 if none), the first template-suffix token, the final token."""
    text = chat_text(tok, row["user"])
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    user_start = text.index(row["user"])
    user_end = user_start + len(row["user"])
    end_to_token = {end: i for i, (start, end) in enumerate(enc["offset_mapping"]) if end > start}
    words = [end_to_token.get(user_start + e, -1) for e in row["ends"]]
    tail = next(i for i, (start, _) in enumerate(enc["offset_mapping"]) if start >= user_end)
    return {"ids": enc["input_ids"], "keys": words + [tail, len(enc["input_ids"]) - 1]}
