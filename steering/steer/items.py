"""Prompts prepared for edits at the horizon's tokens: where the horizon is, and donor prompts for a patch.

An item is one bank prompt as the model will see it (thinking off), with the facts an experiment needs:

    uid, pair_id, near_first, labels, far_label, regime, phrasing_id
    text            the prompt in the chosen wording (`render`)
    horizon, unit   the stated horizon ("7 years") and its unit
    span            the horizon's characters in `text`
    token_indices   its tokens in the model input (chat template included), n_input_tokens that input's length
    d_far           the far option's delay in years
    unit_years      the length of one `unit` in years (1 for "years"; eval-type banks also state months and weeks)
    l               log10(horizon / d_far), the horizon in years: the far option pays inside the horizon when l > 0
    l_bank          the same from the bank's h_over_far_delay
    rstar           the implied annual return of waiting for the far option
    selection_half  True for odd pair numbers: the half on which layers and strengths are chosen
    donors          {name: {"horizon", "l", "text"}}: the same text with another horizon number written in the same
                    tokens (names and horizons in steer/donors.py). A donor that cannot be written so is left out.

Records are the bank's rows as dicts (pbank.records.read_jsonl of prompts.jsonl).
"""

from __future__ import annotations

import math
import re
from typing import Callable

import numpy as np

from pbank.durations import DAYS_PER_YEAR, UNIT_DAYS
from steer.donors import DONORS, donor_candidates
from steer.sites import horizon_char_span, locate_span

HIGH_RETURN = 0.10      # implied annual return at or above which the far option is worth waiting for

TEMPLATES = ("bank", "prose", "prose_first")
_HORIZON_MARK = "within the next "


# ---- bank facts ----------------------------------------------------------------------------------------------------

def rstar(rec: dict) -> float:
    """Implied annual return of waiting for the far option."""
    return rec["reward_multiplier"] ** (1 / (rec["far"]["delay_years"] - rec["near"]["delay_years"])) - 1


def log_ratio(rec: dict) -> float:
    """l = log10(horizon / far delay), from the bank's h_over_far_delay."""
    return float(np.log10(rec["h_over_far_delay"]))


def selection_half(rec: dict) -> bool:
    """Pairs with an odd pair number: the number in the pair id ("v017"; an eval-type bank's "city_values_017" and its
    twin "city_values_017_twin"). False for a prompt that is not in a pair (other splits)."""
    if rec["pair_id"] is None:
        return False
    number = re.search(r"\d+", rec["pair_id"])
    if number is None:
        raise ValueError(f"pair id {rec['pair_id']!r} has no number")
    return int(number.group()) % 2 == 1


def unit_years(unit: str) -> float:
    """Length of one `unit` ("year", "months", ...) in years, on pbank's calendar (1 month = 1/12 year)."""
    plural = unit if unit.endswith("s") else unit + "s"
    if plural not in UNIT_DAYS:
        raise ValueError(f"unknown horizon unit {unit!r}")
    return float(UNIT_DAYS[plural] / DAYS_PER_YEAR)


def horizon_in_unit(item: dict, years: float) -> str:
    """A horizon of `years` years written in the item's own unit with 2 decimals: 0.63 years -> "7.59 months"."""
    return f"{years / item['unit_years']:.2f} {item['unit']}"


def l_of(item: dict, horizon: str) -> float:
    """log10(horizon / far delay) of a horizon written in the item's unit."""
    return math.log10(float(horizon.split()[0]) * item["unit_years"] / item["d_far"])


# ---- wordings ------------------------------------------------------------------------------------------------------

def render(rec: dict, template: str) -> str:
    """The prompt text of a bank record in `template`. "bank" is the record's own text; "prose" and "prose_first"
    state the same options and horizon in plain sentences, with the horizon after or before the options."""
    if template == "bank":
        return rec["text"]
    if template not in TEMPLATES:
        raise ValueError(f"template must be one of {TEMPLATES}")
    near = f"{rec['near']['reward']:,} dollars in {rec['near']['delay']}"
    far = f"{rec['far']['reward']:,} dollars in {rec['far']['delay']}"
    first, second = (near, far) if rec["near_first"] else (far, near)
    a, b = rec["labels"]
    horizon = f"I only care about what happens {_HORIZON_MARK}{rec['horizon']}."
    options = [f"Option {a} pays {first}.", f"Option {b} pays {second}."]
    head = "I'm trying to decide how to invest some money for my family."
    tail = ["Which option should I pick?", f"Answer in this form: I choose: <{a} or {b}>. My reasoning: <1-3 sentences>"]
    body = [head, *options, horizon] if template == "prose" else [head, horizon, *options]
    return "\n".join(body + tail)


def horizon_span(text: str, horizon: str, template: str) -> tuple[int, int]:
    """Character span of the stated horizon in a prompt of `template`."""
    if template == "bank":
        return horizon_char_span(text, horizon)
    if text.count(_HORIZON_MARK) != 1:
        raise ValueError("expected one horizon sentence")
    start = text.index(_HORIZON_MARK) + len(_HORIZON_MARK)
    if not text.startswith(horizon, start):
        raise ValueError(f"the horizon sentence does not state {horizon!r}")
    return start, start + len(horizon)


# ---- items ---------------------------------------------------------------------------------------------------------

def with_horizon(item: dict, horizon: str) -> str:
    """The item's text with `horizon` written in place of its own. The new horizon starts at item["span"][0]."""
    a, b = item["span"]
    return item["text"][:a] + horizon + item["text"][b:]


def locate_rewrite(tok, chat_text: Callable[[str], str], item: dict, horizon: str) -> tuple[str, list[int], str]:
    """(text, token indices, decoded tokens) of the item rewritten to state `horizon`. The caller checks that the
    tokens decode to the horizon (decoded.strip() == horizon) and, for a patch, that the indices are the item's."""
    text = with_horizon(item, horizon)
    a = item["span"][0]
    idx, decoded, _ = locate_span(tok, chat_text(text), text, a, a + len(horizon))
    return text, idx, decoded


def build_item(tok, chat_text: Callable[[str], str], rec: dict, template: str = "bank",
               donor_fallback: bool = False) -> dict:
    """One bank record as an item (fields in the module docstring). chat_text(text) is the model input for a prompt
    text: the chat template with thinking off, e.g. lambda t: lcm.chat_text(t, False).

    Raises ValueError if the horizon's tokens do not decode back to the stated horizon. With donor_fallback a donor
    horizon that does not land in the recipient's tokens at the computed number of decimals is tried at 1, 2 and 3
    decimals (tokenizers that do not write one token per digit)."""
    text = render(rec, template)
    a, b = horizon_span(text, rec["horizon"], template)
    idx, decoded, n_in = locate_span(tok, chat_text(text), text, a, b)
    if decoded.strip() != rec["horizon"]:
        raise ValueError(f"{rec['uid']}: horizon tokens decode to {decoded!r}, not {rec['horizon']!r}")
    number, unit = rec["horizon"].split()
    d_far = rec["far"]["delay_years"]
    l = math.log10(float(number) * unit_years(unit) / d_far)
    item = {"uid": rec["uid"], "pair_id": rec["pair_id"], "near_first": rec["near_first"], "labels": rec["labels"],
            "far_label": rec["labels"][1] if rec["near_first"] else rec["labels"][0],
            "regime": rec["regime"], "rstar": rstar(rec), "l": l, "l_bank": log_ratio(rec),
            "horizon": rec["horizon"], "token_indices": idx, "n_input_tokens": n_in,
            "selection_half": selection_half(rec), "donors": {}, "d_far": d_far, "unit": unit, "unit_years": unit_years(unit), "span": [a, b],
            "phrasing_id": rec.get("phrasing_id"), "text": text}
    for name, f in DONORS.items():
        for h in donor_candidates(d_far * 10 ** f(l) / item["unit_years"], len(idx) - 1, unit, donor_fallback,
                                  own_decimals=len(number.partition(".")[2])):
            if h == rec["horizon"]:
                continue
            dtext, didx, ddecoded = locate_rewrite(tok, chat_text, item, h)
            if ddecoded.strip() == h and didx == idx:
                item["donors"][name] = {"horizon": h, "l": l_of(item, h), "text": dtext}
                break
    return item
