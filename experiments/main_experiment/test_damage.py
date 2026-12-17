import json

import numpy as np
import pytest
import torch

import damage as dm


def test_kl_zero_for_identical_and_positive_otherwise():
    g = torch.Generator().manual_seed(0)
    a = torch.log_softmax(torch.randn(5, 50, generator=g), -1)
    b = torch.log_softmax(torch.randn(5, 50, generator=g), -1)
    assert torch.allclose(dm.kl_rows(a, a), torch.zeros(5), atol=1e-6)
    assert (dm.kl_rows(a, b) > 0).all()


def test_after_site_excludes_the_answer_slot():
    assert dm.after_site(3, 7) == [3, 4, 5, 6]
    with pytest.raises(ValueError):
        dm.after_site(7, 7)


def test_check_suffix():
    dm.check_suffix([1, 2, 9, 9], [5, 9, 9], 2)
    with pytest.raises(ValueError):
        dm.check_suffix([1, 2, 9, 8], [5, 9, 9], 2)


def test_prompt_damage_edit_equal_to_text_has_no_excess():
    g = torch.Generator().manual_seed(1)
    V, labels = 40, (3, 4)
    none = torch.randn(10, V, generator=g)
    text = torch.randn(11, V, generator=g)         # one more token inside the horizon span
    edit = none.clone()
    edit[5:] = text[6:]                             # after the site (5 in the prompt, 6 in the rewrite), edit = text
    d = dm.prompt_damage(none, text, edit, site_none=5, site_text=6, slot_none=9, slot_text=10, label_ids=labels)
    assert d["kl_text"] == pytest.approx(0, abs=1e-6)
    assert d["kl_unedited"] == pytest.approx(d["kl_text_ref"], rel=1e-5)
    assert d["health"] == pytest.approx(1.0)


def test_prompt_damage_flags_lost_label_mass():
    V, labels = 20, (0, 1)
    none = torch.zeros(6, V)
    none[:, :2] = 5.0
    edit = none.clone()
    edit[5, :2] = -5.0                              # answer slot: labels lose their mass
    d = dm.prompt_damage(none, none, edit, 2, 2, 5, 5, labels)
    assert d["health"] < dm.HEALTH_MIN and d["kl_text"] == pytest.approx(0, abs=1e-6)


def test_match_scale_finds_a_matching_scale():
    c, fc, ok, steps = dm.match_scale(lambda c: c ** 2, target=9.0, c0=1.0)
    assert ok and abs(fc / 9 - 1) <= dm.MATCH_TOL and steps < 15


def test_summary(tmp_path):
    rows = [{"exp": "9a", "arm": "replace", "layer": 20, "where": "last", "x": 0.5,
             "kl_text": [0.1, 0.2], "kl_text_ref": [1.0, 1.0], "health": [1.0, 0.5]},
            {"exp": "9a", "arm": "replace", "layer": 20, "where": "last", "x": 0.6,
             "kl_text": [0.1, None], "kl_text_ref": [1.0, 1.0], "health": [1.0, 1.0]}]
    (tmp_path / "damage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = dm.summary(tmp_path, "9a", 20)["replace"]
    assert s["kl_text_median"] == pytest.approx(0.1) and s["unhealthy_share"] == pytest.approx(0.25) and s["n"] == 3


def test_summary_unhealthy_share_ignores_unmeasured_prompts(tmp_path):
    """steer_horizon.py writes null for every measure of a prompt outside --damage N: 2 of 5 prompts measured, both
    unhealthy, is an unhealthy share of 1.0, not 2/5."""
    row = {"exp": "9a", "arm": "replace", "layer": 20, "where": "last", "x": 0.5,
           "kl_text": [0.3, 0.4, None, None, None], "kl_text_ref": [1.0, 1.0, None, None, None],
           "health": [0.5, 0.6, None, None, None]}
    (tmp_path / "damage.jsonl").write_text(json.dumps(row) + "\n")
    s = dm.summary(tmp_path, "9a", 20)["replace"]
    print(f"unhealthy share {s['unhealthy_share']} over n={s['n']}")
    assert s["unhealthy_share"] == pytest.approx(1.0) and s["n"] == 2
