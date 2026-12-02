"""Donor horizons for a donor patch: a second prompt identical to the first except for the horizon number.

A donor patch copies activations token for token, so the donor's horizon must be written in the same number of
tokens as the recipient's. This module is the model-free part: where the donor's horizon should lie, and how to
write a value in a given number of tokens. The caller rewrites the prompt text, tokenises it, and keeps a candidate
only if its horizon occupies the same token indices as the recipient's (steer.sites.locate_horizon).

l = log10(stated horizon / far option's delay): the far option pays inside the horizon when l > 0.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

SHIFT = 0.2

# Where the donor's horizon lies, as a map from the recipient's l to the donor's.
DONORS: dict[str, Callable[[float], float]] = {
    "mirror": lambda l: -l,                                            # the far option's status flips
    "same": lambda l: math.copysign(abs(l) + SHIFT if abs(l) < 0.25 else abs(l) - SHIFT, l),   # same side: the control
    "shiftp": lambda l: l + SHIFT,
    "shiftm": lambda l: l - SHIFT,
}


def donor_horizon(value: float, n_number_tokens: int, unit: str) -> Optional[str]:
    """`value` written with exactly n_number_tokens digit-or-point tokens, for tokenisers in which each digit and
    the point is one token: 8.95 in 4 tokens -> "8.95", 27.93 in 4 -> "27.9". None if that needs fewer than one or
    more than three decimals."""
    decimals = n_number_tokens - 1 - len(str(int(value)))
    if not 1 <= decimals <= 3:
        return None
    return f"{value:.{decimals}f} {unit}"


def donor_candidates(value: float, n_number_tokens: int, unit: str, fallback: bool = False) -> list[str]:
    """Ways to write the donor's horizon, best first: donor_horizon's, then (fallback, for tokenisers that do not
    split numbers digit by digit) the value with 1, 2 and 3 decimals. The caller keeps the first whose tokens line
    up with the recipient's."""
    first = donor_horizon(value, n_number_tokens, unit)
    out = [first] if first else []
    if fallback:
        out += [h for h in (f"{value:.{dec}f} {unit}" for dec in (1, 2, 3)) if h != first]
    return out
