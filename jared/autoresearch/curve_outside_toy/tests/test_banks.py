"""Bank construction: duration labels, token location on the real Qwen3-8B tokenizer, and invariants of banks.jsonl.

    cd jared/autoresearch/curve_outside_toy && HF_HUB_OFFLINE=1 ~/miniconda3/envs/mp/bin/python -m pytest -q tests
"""

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import make_banks as mb  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(mb.MODEL)


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in mb.OUT.open()]


@pytest.mark.parametrize("text,days", [("7 years", 7 * 365.25), ("18-month", 18 * 365.25 / 12), ("1.5 years", 547.875),
                                       ("2 decades", 7305), ("1 century", 36525), ("2 centuries", 73050),
                                       ("1 week", 7), ("30 minutes", 30 / 1440), ("1 fortnight", 14)])
def test_duration_labels(text, days):
    assert mb.duration_log10_days(text) == pytest.approx(math.log10(days))


def test_duration_label_rejects_non_durations():
    with pytest.raises(ValueError):
        mb.duration_log10_days("7 kilometres")


def locate(tok, content, needle):
    messages = [{"role": "user", "content": content}]
    chat = mb.render(tok, messages)
    start, end = mb.span_of(content, needle)
    k = mb.last_token_of_span(tok, chat, content, start, end)
    ids = tok(chat, add_special_tokens=False)["input_ids"]
    return tok.decode([ids[k]])


@pytest.mark.parametrize("content,needle,token", [
    ("Plan for this time horizon: 7 years.", "7 years", " years"),
    ("A loan of 1.5 years, then decide.", "1.5 years", " years"),
    ("We signed an 18-month lease.", "18-month", "month"),
    ("The plant must run until 2045.", "2045", "5"),
])
def test_last_token_of_span(tok, content, needle, token):
    assert locate(tok, content, needle).endswith(token)


def test_span_ending_inside_a_token_is_refused(tok):
    with pytest.raises(ValueError, match="runs past"):
        locate(tok, "Plan for this time horizon: 7 years.", "7 yea")


def test_render_is_thinking_off(tok):
    chat = mb.render(tok, [{"role": "user", "content": "hi"}])
    assert chat.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_every_site_token_ends_its_expression(rows, tok):
    for r in rows:
        assert r["sites"][-1]["role"] == "prompt_end"
        assert r["sites"][-1]["token_index"] == len(r["input_ids"]) - 1
        for s in r["sites"][:-1]:
            assert s["text"].endswith(s["token"].strip()), (r["uid"], s)
            assert tok.decode([r["input_ids"][s["token_index"]]]) == s["token"]


def test_labels(rows):
    for r in rows:
        for s in r["sites"]:
            if s["role"] == "magnitude":
                assert s["log10_days"] is None and math.isfinite(s["magnitude_log10"])
            elif s["role"] != "prompt_end":
                assert math.isfinite(s["log10_days"]), (r["uid"], s)


def test_toy_bank_sites(rows):
    toy = [r for r in rows if r["bank"] == "B0"]
    assert len(toy) == 700
    for r in toy:
        roles = [s["role"] for s in r["sites"]]
        has_horizon = r["meta"]["regime"] != "no_horizon"
        assert roles == (["horizon"] if has_horizon else []) + ["delay", "delay", "prompt_end"]


def test_natural_banks_state_no_horizon(rows):
    for r in rows:
        if r["bank"] in ("B2", "B3"):
            text = "\n".join(m["content"] for m in r["messages"])
            assert "horizon" not in text.lower() and "{" not in text, r["uid"]


def test_persona_rows_differ_only_in_persona(rows):
    persona = [r for r in rows if r["bank"] == "B3"]
    assert len(persona) == 96
    for r in persona:
        assert r["messages"][-1]["content"].count(mb.FIXED_OPTIONS) == 1
        assert [s["text"] for s in r["sites"][:-1]] == ["6 months", "3 years"]
