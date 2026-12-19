"""steer/donors.py: where a donor's horizon lies and how it is written."""

import math

from steer.donors import DONORS, SHIFT, donor_candidates, donor_horizon


def test_donor_maps():
    for l in (-0.45, -0.1, 0.03, 0.3):
        m, s = DONORS["mirror"](l), DONORS["same"](l)
        print(f"l {l:+.2f}: mirror {m:+.2f}, same {s:+.2f}, shiftp {DONORS['shiftp'](l):+.2f}, shiftm {DONORS['shiftm'](l):+.2f}")
        assert m == -l
        assert math.copysign(1, s) == math.copysign(1, l) and math.isclose(abs(abs(s) - abs(l)), SHIFT)
        assert math.isclose(DONORS["shiftp"](l) - l, SHIFT) and math.isclose(l - DONORS["shiftm"](l), SHIFT)
    # the same-side donor moves away from the boundary when close to it, toward it when far, and never across
    assert abs(DONORS["same"](0.1)) > 0.1 and abs(DONORS["same"](0.4)) < 0.4


def test_donor_horizon_keeps_the_token_count():
    assert donor_horizon(8.95, 4, "years") == "8.95 years"
    assert donor_horizon(27.93, 4, "years") == "27.9 years"
    assert donor_horizon(1.794, 4, "years") == "1.79 years"
    assert donor_horizon(140.0, 5, "years") == "140.0 years"
    for value, n in ((8.95, 4), (27.93, 4), (140.0, 5), (3.14159, 5)):
        h = donor_horizon(value, n, "years").split()[0]
        assert len(h) == n                                   # one token per digit and for the point
    assert donor_horizon(27.93, 3, "years") is None          # would need no decimals
    assert donor_horizon(2.5, 7, "years") is None            # would need five decimals


def test_donor_candidates():
    assert donor_candidates(8.95, 4, "years") == ["8.95 years"]
    assert donor_candidates(27.93, 3, "years") == []
    got = donor_candidates(8.95, 4, "years", fallback=True)
    print(f"candidates with fallback: {got}")
    assert got == ["8.95 years", "8.9 years", "8.950 years"]         # the digit-per-token form first, no repeats
    assert len(got) == len(set(got))
    assert donor_candidates(27.93, 3, "years", fallback=True) == ["27.9 years", "27.93 years", "27.930 years"]


def test_donor_candidates_try_the_recipients_decimals_first():
    # a recipient written "10.71 years": its own 2 decimals first, then the usual order without repeats
    got = donor_candidates(27.934, 3, "years", fallback=True, own_decimals=2)
    assert got == ["27.93 years", "27.9 years", "27.934 years"]
    # without fallback, or with a count outside 1..3, nothing changes
    assert donor_candidates(8.95, 4, "years", own_decimals=1) == ["8.95 years"]
    assert donor_candidates(27.93, 3, "years", fallback=True, own_decimals=0) == \
        donor_candidates(27.93, 3, "years", fallback=True)
