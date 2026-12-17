"""trace_horizons: which horizon a trace reasons with."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prompt_bank"))

import trace_horizons as th

TRACE = ("<think>\nThe options are $1,000 in 6 months and $50,000 in 10 years. The time horizon given is 1.79 decades, "
         "which is 17.9 years. Wait, maybe the horizon is 1.79 years? No: the 10-year option fits the 18-year period, "
         "since 10 years is within the horizon. So over the 17.9 years ...\n</think>\n\nI choose: b). Within 1.79 years")


def test_durations_reads_numbers_units_and_hyphens():
    got = th.durations("about 1,200 years, a 4.05-year plan, 3 centuries and 2 Weeks; 7years")
    assert [round(y, 4) for _, y in got] == [1200.0, 4.05, 300.0, round(14 / 365.25, 4), 7.0]


def test_read_trace_drops_delays_and_adopts_the_most_mentioned_value():
    t = th.read_trace(TRACE, "1.79 years", "1.79 decades", ["6 months", "10 years"])
    # mentions: 17.9 (1.79 decades), 17.9, 1.79 years, 18 (log10(18/17.9) < tol), 17.9; "10 years" is a delay;
    # the 1.79 years after </think> is not reasoning
    assert t["n_mentions"] == 5 and t["names_target"] and t["names_stated"]
    assert t["adopted_years"] == pytest.approx(17.9) and t["error_decades"] == pytest.approx(0.0)
    noop = th.read_trace(TRACE.replace("decades", "years").replace("17.9 years", "1.79 years")
                         .replace("18-year", "2-year"), "1.79 years", "1.79 decades", ["6 months", "10 years"])
    assert noop["adopted_years"] == pytest.approx(1.79) and noop["error_decades"] == pytest.approx(1.0)
    assert noop["names_target"] is False


def test_a_delay_equal_to_the_target_is_kept_and_no_mention_gives_no_error():
    t = th.read_trace("<think>the horizon is 10 years.</think>", "1 year", "10 years", ["6 months", "10 years"])
    assert t["n_mentions"] == 1 and t["names_target"]
    none = th.read_trace("<think>no durations at all</think>", "1 year", None, [])
    assert none["adopted_years"] is None and none["error_decades"] is None and none["names_target"] is None


def test_adopted_breaks_ties_toward_the_later_value():
    assert th.adopted([1.0, 10.0]) == 10.0 and th.adopted([]) is None
    assert th.adopted([10.0, 1.0, 1.01, 10.0, 10.0]) == 10.0
