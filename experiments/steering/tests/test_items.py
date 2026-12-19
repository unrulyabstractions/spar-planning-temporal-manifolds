"""steer/items.py: wordings, the horizon's place, donor prompts. The tokenizer checks run on the real Gemma 4,
Qwen3.5, Qwen3 and phi-4 tokenizers over the bank's 200 verification prompts (skipped if a tokenizer is not cached)."""

import math
from collections import Counter

import pytest

from pbank.records import read_jsonl
from steer.donors import DONORS
from steer.items import (TEMPLATES, build_item, horizon_in_unit, horizon_span, l_of, locate_rewrite, render, rstar,
                         selection_half, unit_years, with_horizon)
from steer.sites import locate_horizon
from fixtures import BANK


def verification():
    return [r for r in read_jsonl(BANK / "prompts.jsonl") if r["split"] == "verification"]


def tokenizer(model_id):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except OSError:
        pytest.skip(f"{model_id} tokenizer not cached")


def chat_text_of(tok):
    return lambda text: tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)


def test_every_wording_states_the_horizon_once_where_horizon_span_says():
    recs = verification()
    assert len(recs) == 200
    for template in TEMPLATES:
        for rec in recs:
            text = render(rec, template)
            a, b = horizon_span(text, rec["horizon"], template)
            assert text[a:b] == rec["horizon"]
            if template != "bank":
                near = f"{rec['near']['reward']:,} dollars in {rec['near']['delay']}"
                far = f"{rec['far']['reward']:,} dollars in {rec['far']['delay']}"
                assert text.count(near) == 1 and text.count(far) == 1
                assert (text.index(near) < text.index(far)) == rec["near_first"]            # option order kept
                assert (a < text.index("Option ")) == (template == "prose_first")
    rec = recs[0]
    print(render(rec, "prose_first"))
    assert render(rec, "bank") == rec["text"]
    with pytest.raises(ValueError):
        render(rec, "haiku")
    with pytest.raises(ValueError):
        horizon_span(render(rec, "prose"), "999 years", "prose")


def test_bank_facts():
    rec = {"reward_multiplier": 2, "near": {"delay_years": 0.5}, "far": {"delay_years": 2.0}, "pair_id": "v017"}
    print(f"doubling over 1.5 years: implied annual return {rstar(rec):.4f}")
    assert rstar(rec) == pytest.approx(2 ** (1 / 1.5) - 1)
    assert selection_half(rec) and not selection_half({"pair_id": "v018"})


def test_selection_half_of_eval_type_pair_ids():
    # eval-type banks (prompt_bank/data/evaltype): an item's base, swap and twin share its number
    assert selection_half({"pair_id": "city_values_017"}) and selection_half({"pair_id": "city_values_017_twin"})
    assert not selection_half({"pair_id": "coding_agent_000"}) and not selection_half({"pair_id": None})
    with pytest.raises(ValueError):
        selection_half({"pair_id": "no_number"})


def test_with_horizon_changes_only_the_span():
    item = {"text": "pick over: 7 years. Go.", "span": [11, 18]}
    assert item["text"][11:18] == "7 years"
    assert with_horizon(item, "12.5 years") == "pick over: 12.5 years. Go."


# phi-4 writes digits in chunks ("10.71" is "10" "." "71"), so its donors need --donor-fallback
REAL_TOKENIZERS = [("Qwen/Qwen3.5-2B", False), ("google/gemma-4-31B-it", False), ("Qwen/Qwen3-14B", False),
                   ("microsoft/phi-4", True)]


@pytest.mark.parametrize("model_id,donor_fallback", REAL_TOKENIZERS)
@pytest.mark.parametrize("template", TEMPLATES)
def test_items_and_donors_on_real_tokenizers(model_id, donor_fallback, template):
    tok = tokenizer(model_id)
    chat_text = chat_text_of(tok)
    items = [build_item(tok, chat_text, rec, template, donor_fallback) for rec in verification()]
    ids_of = lambda text: tok(chat_text(text), add_special_tokens=False)["input_ids"]
    n_donors, worst = Counter(), 0.0
    for it in items:
        ids = ids_of(it["text"])
        assert len(ids) == it["n_input_tokens"]
        assert tok.decode([ids[k] for k in it["token_indices"]]).strip() == it["horizon"]
        a, b = it["span"]
        assert it["text"][a:b] == it["horizon"]
        assert it["l"] == pytest.approx(math.log10(float(it["horizon"].split()[0]) / it["d_far"]))
        assert abs(it["l"] - it["l_bank"]) < 0.01
        for name, donor in it["donors"].items():
            n_donors[name] += 1
            assert donor["text"] == it["text"][:a] + donor["horizon"] + it["text"][b:] and donor["horizon"] != it["horizon"]
            d_ids = ids_of(donor["text"])
            # a patch copies token for token: same length, and the horizon in the same tokens
            assert len(d_ids) == len(ids)
            assert tok.decode([d_ids[k] for k in it["token_indices"]]).strip() == donor["horizon"]
            assert [k for k in range(len(ids)) if ids[k] != d_ids[k]] and \
                set(k for k in range(len(ids)) if ids[k] != d_ids[k]) <= set(it["token_indices"])
            worst = max(worst, abs(donor["l"] - DONORS[name](it["l"])))
            if name == "mirror":
                assert donor["l"] * it["l"] < 0
    print(f"{model_id}, {template}: donors per kind {dict(n_donors)} of {len(items)}; horizon tokens per prompt "
          f"{dict(sorted(Counter(len(it['token_indices']) for it in items).items()))}; "
          f"largest |donor l - intended l| {worst:.4f} decades (rounding of the written number)")
    assert n_donors["mirror"] >= 150 and worst < 0.03
    if template == "bank":             # the same tokens as steer.sites.locate_horizon
        for rec, it in zip(verification(), items):
            assert locate_horizon(tok, chat_text(rec["text"]), rec["text"], rec["horizon"]).token_indices == it["token_indices"]


@pytest.mark.parametrize("model_id,donor_fallback", REAL_TOKENIZERS)
def test_centroid_rewrites_on_real_tokenizers(model_id, donor_fallback):
    # steer_horizon.py --absolute: every item, and every extraction prompt the centroids are averaged over, rewritten
    # to each of the 25 targets must decode back to the target, with the edited site (the last horizon token) the unit
    tok = tokenizer(model_id)
    chat_text = chat_text_of(tok)
    targets = [round(-0.2 + 0.1 * k, 1) for k in range(25)]
    extraction = [r for r in read_jsonl(BANK / "prompts.jsonl") if r["split"] == "extraction" and r["horizon"]]
    prompts = [build_item(tok, chat_text, rec, "bank", donor_fallback) for rec in verification()]
    prompts += [{"text": rec["text"], "span": list(horizon_span(rec["text"], rec["horizon"], "bank")), "unit": "years",
                 "unit_years": 1.0} for rec in extraction]
    for pr in prompts:
        for t in targets:
            h = horizon_in_unit(pr, 10 ** t)
            text, idx, decoded = locate_rewrite(tok, chat_text, pr, h)
            ids = tok(chat_text(text), add_special_tokens=False)["input_ids"]
            assert decoded.strip() == h and tok.decode([ids[idx[-1]]]) == " years"
    print(f"{model_id}: {len(prompts)} prompts x {len(targets)} targets rewritten, each decodes back and ends at ' years'")


def test_locate_rewrite_follows_the_new_horizon():
    tok = tokenizer("Qwen/Qwen3.5-2B")
    chat_text = chat_text_of(tok)
    item = build_item(tok, chat_text, verification()[0], "bank")
    text, idx, decoded = locate_rewrite(tok, chat_text, item, "123.45 years")
    print(f"{item['horizon']!r} at tokens {item['token_indices']} -> '123.45 years' at {idx}, decoded {decoded!r}")
    assert decoded.strip() == "123.45 years" and idx[0] == item["token_indices"][0] and "123.45 years" in text


def test_horizon_units_convert_to_years():
    assert unit_years("years") == unit_years("year") == 1.0
    assert unit_years("months") == pytest.approx(1 / 12) and unit_years("week") == pytest.approx(7 / 365.25)
    with pytest.raises(ValueError):
        unit_years("fortnights")
    item = {"unit": "months", "unit_years": unit_years("months"), "d_far": 2.0}
    h = horizon_in_unit(item, 0.63)
    assert h == "7.56 months"                     # 0.63 years, not "0.63 months"
    assert l_of(item, h) == pytest.approx(math.log10(0.63 / 2.0), abs=1e-3)


def test_items_stated_in_months_on_a_real_tokenizer():
    # eval-type banks state horizons in months and weeks: l, donors and rewrites must read them as years
    tok = tokenizer("Qwen/Qwen3.5-2B")
    chat_text = chat_text_of(tok)
    for rec in verification()[:20]:
        number = float(rec["horizon"].split()[0])
        months = f"{number * 12:g} months"
        rec = {**rec, "horizon": months, "text": rec["text"].replace(rec["horizon"], months)}
        it = build_item(tok, chat_text, rec, "bank", donor_fallback=True)
        assert it["unit"] == "months" and abs(it["l"] - it["l_bank"]) < 0.01
        for name, donor in it["donors"].items():
            assert donor["horizon"].endswith(" months") and abs(donor["l"] - DONORS[name](it["l"])) < 0.03
        years = 10 ** 0.3
        h = horizon_in_unit(it, years)
        text, idx, decoded = locate_rewrite(tok, chat_text, it, h)
        assert decoded.strip() == h and l_of(it, h) == pytest.approx(math.log10(years / it["d_far"]), abs=0.01)
