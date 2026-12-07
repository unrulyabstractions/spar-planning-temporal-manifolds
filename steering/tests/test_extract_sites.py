"""The horizon read sites of extract.py: which tokens, NaN rows without a horizon, and the mean (Qwen3-8B tokenizer)."""

import numpy as np
import pytest

import extract
from fixtures import BANK
from pbank.records import load_prompts
from steer.activations import HORIZON_POSITIONS, POSITIONS
from steer.sites import locate_horizon

MODEL_ID = "Qwen/Qwen3-8B"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    except OSError:
        pytest.skip(f"{MODEL_ID} tokenizer not cached")


def chat(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def test_positions_include_the_horizon_sites():
    assert HORIZON_POSITIONS == ("horizon_last", "horizon_mean") and set(HORIZON_POSITIONS) <= set(POSITIONS)


def test_horizon_sites_are_the_phrase_tokens(tok):
    recs = [r for r in load_prompts(BANK) if r.horizon is not None]
    assert recs
    for r in recs:
        site = locate_horizon(tok, chat(tok, r.text), r.text, r.horizon)
        assert site.decoded.strip() == r.horizon
        # horizon_last is the unit token, the last of the phrase
        assert site.tokens[-1].strip() and site.token_indices[-1] == max(site.token_indices)
        assert not site.tokens[-1].strip().isdigit()


def test_horizon_vectors_last_and_mean():
    rows = np.random.default_rng(0).normal(size=(3, 5)).astype(np.float32)
    last, mean = extract.horizon_vectors(rows, 5)
    assert np.array_equal(last, rows[-1])
    np.testing.assert_allclose(mean, rows.mean(axis=0), rtol=1e-6)
    assert last.dtype == mean.dtype == np.float32


def test_single_token_phrase_mean_equals_last():
    rows = np.arange(4, dtype=np.float32)[None]
    last, mean = extract.horizon_vectors(rows, 4)
    assert np.array_equal(last, mean)


def test_unlocatable_horizons_are_listed_not_fatal(tok):
    """A horizon that can't be located (no CONSTRAINT line, as in an eval-type prompt) or whose tokens spell more than
    it ("3 year" inside "3 years") is listed as a failure; the other prompts' sites are still found."""
    from dataclasses import replace
    from types import SimpleNamespace
    recs = [r for r in load_prompts(BANK) if r.horizon is not None][:3]
    good = recs[0]
    no_constraint = replace(recs[1], uid="no-constraint", text=recs[1].text.replace("CONSTRAINT: ", "Note: "))
    assert "3 years" not in recs[2].text
    merged = replace(recs[2], uid="merged", horizon="3 year",
                     text=recs[2].text.replace(recs[2].horizon, "3 years"))
    model = SimpleNamespace(tok=tok, chat_text=lambda text, thinking: chat(tok, text))
    sites, failures = extract.audit_horizons(model, [good, no_constraint, merged], thinking=False)
    assert list(sites) == [good.uid] and sites[good.uid].decoded.strip() == good.horizon
    assert [f["uid"] for f in failures] == ["no-constraint", "merged"]
    assert "CONSTRAINT" in failures[0]["reason"] and "decode back" in failures[1]["reason"]


def test_no_horizon_gives_nan_rows():
    last, mean = extract.horizon_vectors(np.zeros((0, 5), np.float32), 5)
    assert last.shape == mean.shape == (5,) and np.isnan(last).all() and np.isnan(mean).all()
    assert last.dtype == mean.dtype == np.float32


def test_no_horizon_prompts_exist_in_the_fixture_bank():
    assert any(r.horizon is None for r in load_prompts(BANK))
