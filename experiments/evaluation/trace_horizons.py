"""Which horizon a thinking-on trace reasons with, read from its text (precision_card/SPEC.md).

A *horizon mention* is a duration ("18.23 decades", "182.3 years", "a 4-year period") with a horizon word ("horizon",
"time frame", "timeframe", "period") within CONTEXT_BEFORE characters before it or CONTEXT_AFTER after it, whose value
is not one of the options' delays (the reasoning restates those constantly, also next to the word "horizon"). Values
are compared in log10 years with tolerance TOL_DECADES, so "1.79 decades", "17.9 years" and "an 18-year horizon" are
one value.

The *adopted* horizon is the value mentioned most often (each mention counts every mention within tolerance of it;
ties go to the later mention): the horizon the reasoning keeps returning to, not the first one it quotes.
"""

from __future__ import annotations

import math
import re

import patching

DURATION_RE = re.compile(r"(?<![\w.,])(\d+(?:,\d{3})*(?:\.\d+)?)[\s-]*"
                         r"(seconds?|minutes?|hours?|days?|weeks?|months?|years?|decades?|century|centuries)\b", re.I)
HORIZON_WORDS = ("horizon", "time frame", "timeframe", "period")
CONTEXT_BEFORE, CONTEXT_AFTER = 40, 25
TOL_DECADES = 0.025


def think_part(text: str) -> str:
    """The reasoning: the trace up to its end-of-thinking token (all of it if the thinking never closed)."""
    return text.split("</think>", 1)[0]


def durations(text: str) -> list[tuple[int, float]]:
    """(character offset, years) of every number + unit duration in the text."""
    out = []
    for m in DURATION_RE.finditer(text):
        unit = m[2].lower()
        unit = "century" if unit.startswith("centur") else unit.rstrip("s")
        out.append((m.start(), float(m[1].replace(",", "")) * patching.YEARS_PER_UNIT[unit]))
    return out


def same_value(a: float, b: float) -> bool:
    return a > 0 and b > 0 and abs(math.log10(a / b)) <= TOL_DECADES


def horizon_mentions(think: str, delays_years=(), keep_years=()) -> list[float]:
    """Years of each horizon mention, in order. A value equal to a delay is dropped unless it is also one of
    keep_years (the stated or target horizon can coincide with a delay)."""
    low = think.lower()
    out = []
    for start, years in durations(think):
        window = low[max(0, start - CONTEXT_BEFORE): start + CONTEXT_AFTER]
        if not any(w in window for w in HORIZON_WORDS):
            continue
        if any(same_value(years, d) for d in delays_years) and not any(same_value(years, k) for k in keep_years):
            continue
        out.append(years)
    return out


def adopted(mentions: list[float]) -> float | None:
    """The value mentioned most often (see the module doc), or None with no mention."""
    best, best_count = None, 0
    for years in mentions:
        count = sum(same_value(years, other) for other in mentions)
        if count >= best_count:
            best, best_count = years, count
    return best


def read_trace(text: str, stated: str, target: str | None, delays: list[str]) -> dict:
    """Horizon facts of one trace: how many horizon mentions, whether it names the stated horizon and the target,
    the adopted horizon (years) and its error against the target in decades, |log10(adopted / target)|."""
    stated_y = patching.horizon_years(stated)
    target_y = patching.horizon_years(target) if target else None
    keep = [stated_y] + ([target_y] if target_y else [])
    mentions = horizon_mentions(think_part(text), [patching.horizon_years(d) for d in delays], keep)
    chosen = adopted(mentions)
    return {"n_mentions": len(mentions), "adopted_years": chosen,
            "names_stated": any(same_value(m, stated_y) for m in mentions),
            "names_target": any(same_value(m, target_y) for m in mentions) if target_y else None,
            "error_decades": abs(math.log10(chosen / target_y)) if chosen and target_y else None}
