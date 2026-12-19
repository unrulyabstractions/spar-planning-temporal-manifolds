"""Finding and editing the horizon a thinking trace writes (trace_edit.py), with the real Qwen3-8B tokenizer."""

import pytest

import replay_eval as re_
import trace_edit as te

transformers = pytest.importorskip("transformers")

TRACE = ("<think>\nThe time horizon is 1.79 years. A 1.79-year plan is short; 11.79 years would be long, and 1.795 "
         "years is not it. Over 1.79 Years, option a pays in 5 years. Is 1.79 decades meant? No: 1.79 years.\n"
         "</think>\n\nI choose: a) because 1.79 years")


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3-8B tokenizer not in the local cache")


def test_mentions_find_whole_numbers_with_any_unit_and_separator():
    found = te.mentions(TRACE, "1.79")
    assert [TRACE[m.start:m.end] for m in found] == ["1.79 years", "1.79-year", "1.79 Years", "1.79 decades",
                                                      "1.79 years", "1.79 years"]
    assert [m.rung for m in found] == ["year", "year", "year", "decade", "year", "year"]


def test_written_rungs_stop_at_the_think_close():
    assert te.written_rungs(TRACE, "1.79 years") == ["year", "year", "year", "decade", "year"]
    assert te.written_rungs("no close: 2 decades and 2 years", "2 years") == ["decade", "year"]


@pytest.mark.parametrize("unit, steps, want", [
    ("years", 1, "decades"), ("years", -1, "months"), ("year", 1, "decade"), ("Year", -1, "Month"),
    ("YEARS", 1, "DECADES"), ("decades", 1, "centuries"), ("century", -1, "decade")])
def test_stepped_unit_keeps_number_and_case(unit, steps, want):
    assert te.stepped_unit(unit, steps) == want


@pytest.mark.parametrize("number, sign, want", [
    ("1.79", 1, "1.80"), ("1.79", -1, "1.78"), ("4.05", -1, "4.04"), ("1.2", 1, "1.3"), ("7", 1, "8"),
    ("40.56", 1, "40.57"), ("9.99", 1, "10.00")])
def test_nudged_number(number, sign, want):
    assert te.nudged_number(number, sign) == want


def test_horizon_edits_touch_only_restatements_in_the_thinking():
    text_of = lambda edits: apply(TRACE, edits)        # noqa: E731
    up = text_of(te.horizon_edits(TRACE, "1.79 years", "unit", 1))
    assert up.startswith("<think>\nThe time horizon is 1.79 decades. A 1.79-decade plan")
    assert "11.79 years" in up and "1.795 years" in up and "in 5 years" in up       # other numbers untouched
    assert "1.79 Decades, option" in up and "No: 1.79 decades.\n</think>" in up
    assert up.endswith("because 1.79 years")                                     # the answer is not edited
    down = text_of(te.horizon_edits(TRACE, "1.79 years", "unit", -1))
    assert "1.79-month plan" in down and "Is 1.79 decades meant" in down           # the existing source mention stays
    first = text_of(te.horizon_edits(TRACE, "1.79 years", "unit", 1, "first"))
    assert first.count("1.79 decades") == 2 and "1.79-year plan" in first            # its own + the existing one
    last = text_of(te.horizon_edits(TRACE, "1.79 years", "unit", 1, "last"))
    assert "No: 1.79 decades." in last and "horizon is 1.79 years" in last
    sham = text_of(te.horizon_edits(TRACE, "1.79 years", "digit", 1))
    assert "horizon is 1.80 years" in sham and "1.80-year" in sham and "1.79 decades" in sham


def test_horizon_edits_put_a_source_rung_back():
    back = apply(TRACE, te.horizon_edits(TRACE, "1.79 years", "unit", -1, rung="decade"))
    assert "Is 1.79 years meant" in back and back.count("decades") == 0
    assert apply(TRACE, te.horizon_edits(TRACE, "1.79 years", "unit", 1, rung="month")) == TRACE   # none written


def apply(text, edits):
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def test_splice_reencodes_only_the_edited_tokens(tok):
    ids = tok.encode(TRACE, add_special_tokens=False)
    assert tok.decode(ids, skip_special_tokens=False) == TRACE
    assert b"".join(te.token_bytes(tok, ids)).decode() == TRACE
    for mode, sign in (("unit", 1), ("unit", -1), ("digit", 1), ("digit", -1)):
        edits = te.horizon_edits(TRACE, "1.79 years", mode, sign)
        new = te.splice(tok, ids, edits)
        assert tok.decode(new, skip_special_tokens=False) == apply(TRACE, edits)
        # the ids before the first edit and after the last are the original ones
        n_before = len(tok.encode(TRACE[:TRACE.index("1.79")], add_special_tokens=False))
        assert new[:n_before] == ids[:n_before]
        tail = ids[-8:]
        assert new[-8:] == tail
    # the unit swap " years" -> " decades" is one token for one token
    edits = te.horizon_edits(TRACE, "1.79 years", "unit", 1, "first")
    assert len(te.splice(tok, ids, edits)) == len(ids)
    assert te.splice(tok, ids, []) == ids


def test_splice_keeps_non_canonical_neighbours(tok):
    # a generated sequence need not be the tokenizer's own encoding: tokens outside the edit keep their ids
    text = "horizon 2.5 years ok"
    canonical = tok.encode(text, add_special_tokens=False)
    odd = sum((tok.encode(part, add_special_tokens=False) for part in ("h", "orizon", " 2.5 years ok")), [])
    assert tok.decode(odd) == text and odd != canonical
    new = te.splice(tok, odd, te.horizon_edits(text, "2.5 years", "unit", -1))
    assert tok.decode(new) == "horizon 2.5 months ok"
    assert new[:2] == odd[:2]


def test_splice_handles_special_tokens_and_multibyte_text(tok):
    text = "<think>\n≈ 3.8 years — “3.8-year” ✓\n</think>\n\nI choose:"
    ids = tok.encode(text, add_special_tokens=False)
    edits = te.horizon_edits(text, "3.8 years", "unit", 1)
    new = te.splice(tok, ids, edits)
    assert tok.decode(new, skip_special_tokens=False) == "<think>\n≈ 3.8 decades — “3.8-decade” ✓\n</think>\n\nI choose:"


def test_names_horizon_reads_hyphen_and_singular_forms():
    assert re_.names_horizon("a 1.79-decade horizon", "1.79 decades")
    assert re_.names_horizon("over 1.79 Decades", "1.79 decades")
    assert not re_.names_horizon("over 1.79 years", "1.79 decades")
    assert not re_.names_horizon("over 11.79 decades", "1.79 decades")
    assert re_.names_horizon("until your newborn child starts preschool.", "until your newborn child starts preschool")


def test_score_rows_reads_the_given_ids_under_the_edit(tok):
    import numpy as np
    import torch
    import patching
    from test_patching import make_replayer
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    rep, items = make_replayer(tok, model, ["7 years", "110 minutes"], "horizon")
    by_uid = {it["uid"]: it for it in items}
    ids = {it["uid"]: rep.seqs(it)[1] for it in items}
    rows = [{"uid": u, "sign": s, "ids": ids[u]} for s in (1, -1) for u in ids]
    full = patching.PatchEdit(source="unit")
    got = te.score_rows(rep, by_uid, rows, full)
    for s in (1, -1):
        want, _ = rep.run(items, full, float(s))
        assert np.allclose([r["y"] for r in got if r["sign"] == s], want, atol=1e-5)
    plain = te.score_rows(rep, by_uid, rows, None)
    assert np.allclose([r["y"] for r in plain if r["sign"] == 1], rep.unsteered(items)[0], atol=1e-5)
    # other reasoning ids are read as given
    other = te.score_rows(rep, by_uid, [{"uid": u, "sign": 0, "ids": v[:-1] + [7]} for u, v in ids.items()], None)
    assert not np.allclose([r["y"] for r in other], rep.unsteered(items)[0])
