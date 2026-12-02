"""Invariants of the written banks (bank.py), on the real tokenizer."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import bank as B  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(B.MODEL)


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in open(HERE / "bank.jsonl")]


def test_sweep_is_complete(rows):
    per = defaultdict(set)
    for r in rows:
        if r["kind"] == "sweep":
            per[r["ctx"]].add((r["ratio"], r["far_delay"], r["near_first"]))
    assert len(per) == len(B.contexts())
    assert all(len(v) == len(B.RATIOS) * len(B.FAR_DELAYS) * 2 for v in per.values())


def test_labels_follow_the_order(rows, tok):
    a, b = tok(" a", add_special_tokens=False)["input_ids"][0], tok(" b", add_special_tokens=False)["input_ids"][0]
    for r in rows[:500]:
        text = tok.decode(r["input_ids"])
        far_line = f"{B.RATIOS[r['ratio']]:,} dollars in {r['far_delay']}."
        assert ((f"a) {far_line}" in text) == (not r["near_first"])) and (f"b) {far_line}" in text) == r["near_first"]
        assert (r["near_id"], r["far_id"]) == ((a, b) if r["near_first"] else (b, a))
        assert text.endswith("</think>\n\nI choose:")


def test_no_cue_equals_a_far_delay():
    cues = B.EXPLICIT + B.NEWBORN_AGE + B.FIT_HORIZONS
    assert not set(cues) & set(B.FAR_DELAYS)
    assert not {f"{a} years" for a, _ in B.AGES} & set(B.FAR_DELAYS)
    assert not set(B.EXPLICIT) & set(B.FIT_HORIZONS)          # the probe's check values are unseen in its fit


def test_cue_sites_decode_to_the_cue(rows, tok):
    seen = Counter()
    for r in rows:
        if seen[r["cls"]] >= 6 or r["pos"]["cue_first"] is None:
            continue
        seen[r["cls"]] += 1
        p = r["pos"]
        span = tok.decode(r["input_ids"][p["cue_first"]:p["cue_last"] + 1]).strip()
        if r["cls"] in ("explicit_T", "explicit_P", "fit_T", "fit_P"):
            assert span == r["cue"]
        elif r["frame"] == "T":
            assert span == r["cue"]
        else:
            assert len(span) > 20 and span[-1].isalpha()            # a persona, without its full stop
        if r["age"] is not None:
            assert tok.decode([r["input_ids"][p["age_tok"]]]).strip() == str(r["age"])[-1]
            assert p["cue_first"] <= p["age_tok"] <= p["cue_last"]
    assert {"life", "calendar", "persona_user", "persona_system", "age_new", "age_b3"} <= set(seen)


def test_classes_and_intervals():
    ctxs = B.contexts()
    n = Counter(c["cls"] for c in ctxs)
    assert n["persona_user"] == 40 and n["age_b3"] == 8 and n["persona_system"] == 48 and n["age_new"] == 24
    for c in ctxs:
        if c["cls"] in ("open", "none_T", "none_P"):
            assert c["interval"] is None
        else:
            lo, hi = c["interval"]
            assert 0 < lo <= hi
    # number-free classes carry no digit in the cue text
    for c in ctxs:
        if c["cls"] in ("life", "calendar", "vague", "persona_user", "persona_system"):
            assert not any(ch.isdigit() for ch in c["cue_text"])


def test_think_subset_is_interleaved():
    order = B.think_contexts(B.contexts())
    assert len(order) == 9 + 9 + 5 + 8 + 2 + 1 + 9 + 12 + 12 + 8 + 1
    first = {c["cls"] for c in order[:11]}
    assert len(first) == 11                     # one of every group before any repeats
