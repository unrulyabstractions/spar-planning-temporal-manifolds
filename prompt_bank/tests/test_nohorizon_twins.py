"""No-horizon twins (tools/make_nohorizon_twins.py): each twin is its verification source minus the CONSTRAINT line,
keeps the options, labels and order, and pairs with its order-swapped sibling."""

import sys
from pathlib import Path

import pytest

from pbank.records import load_prompts

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_nohorizon_twins as twins  # noqa: E402


def verification_pairs(n):
    rows = [r for r in load_prompts(ROOT / "data" / "t0_s0") if r.split == "verification"]
    pair_ids = sorted({r.pair_id for r in rows})[:n]
    return [r for r in rows if r.pair_id in pair_ids]


def test_twin_is_the_source_without_its_constraint_line():
    for src in verification_pairs(5):
        t = twins.twin_of(src)
        lost = [ln for ln in src.text.split("\n") if ln not in t.text.split("\n")]
        assert len(lost) == 1 and lost[0].startswith("CONSTRAINT:")
        assert (t.horizon, t.regime, t.h_over_far_delay, t.correct_option) == (None, "no_horizon", None, None)
        assert (t.near, t.far, t.near_first, tuple(t.labels), t.split) == \
            (src.near, src.far, src.near_first, tuple(src.labels), "verification")
        assert t.pair_id == f"{src.pair_id}-nh" and t.uid == f"{src.uid}-nh"


def test_twins_of_a_pair_are_a_pair_in_both_orders():
    by = {}
    for t in map(twins.twin_of, verification_pairs(4)):
        by.setdefault(t.pair_id, []).append(t.near_first)
    assert all(sorted(v) == [False, True] for v in by.values())


@pytest.mark.parametrize("text", ["a\nb", "a\nCONSTRAINT: x\nCONSTRAINT: y"])
def test_without_constraint_needs_exactly_one_constraint_line(text):
    with pytest.raises(ValueError):
        twins.without_constraint(text)
