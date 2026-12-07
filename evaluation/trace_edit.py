"""Find and edit the horizon a thinking trace writes, at the token level (jared/autoresearch/trace_reread/SPEC.md).

A mention is the stated horizon's number followed by a time unit: "1.79 years", "1.79-year", "1.79 Decades". Its
rung is the unit (patching.UNITS), so in a trace generated under a unit-rung patch, "1.79 decades" is the +1 source
and "1.79 months" the -1 source.

Edits work on the generated token ids, not on a re-tokenized string: only the tokens that overlap an edited
character span are re-encoded, and every other token keeps its id. So an edited trace differs from the original only
where the text changed, and the readout position (the end of the reasoning, just before the label) needs no search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

from patching import PLURAL, UNITS

SINGULAR = {**{u: u for u in UNITS}, **{p: u for u, p in PLURAL.items()}}
# longest first, so "decades" is not read as "decade" + "s"
UNIT_ALTERNATIVES = "|".join(sorted(SINGULAR, key=len, reverse=True))


@dataclass(frozen=True)
class Mention:
    start: int            # character span of the whole mention in the text
    end: int
    number: str           # as written
    unit: str             # as written ("Years", "year", ...)
    unit_start: int       # character span of the unit word
    rung: str             # the singular unit (patching.UNITS)


def mention_pattern(number: str) -> re.Pattern:
    """`number` (not part of a longer number: "1.7" does not match in "11.7" or "1.75") then a space, a hyphen or
    both, then a time unit as a whole word."""
    return re.compile(rf"(?<![\d.,]){re.escape(number)}(?![\d])(?:\s?-\s?|\s+)(?P<unit>{UNIT_ALTERNATIVES})(?![A-Za-z])",
                      re.IGNORECASE)


def mentions(text: str, number: str) -> list[Mention]:
    """Every mention of `number` with a time unit in `text`, in order."""
    return [Mention(m.start(), m.end(), number, m["unit"], m.start("unit"), SINGULAR[m["unit"].lower()])
            for m in mention_pattern(number).finditer(text)]


def think_end(text: str) -> int:
    """Character index where the thinking ends (the first "</think>"), or the text's length if it never closes."""
    i = text.find("</think>")
    return len(text) if i < 0 else i


def written_rungs(text: str, horizon: str) -> list[str]:
    """The rung of every mention of the horizon's number inside the thinking, in order: ["year", "decade", ...]."""
    number = horizon.split(" ", 1)[0]
    stop = think_end(text)
    return [m.rung for m in mentions(text, number) if m.end <= stop]


def _same_case(word: str, like: str) -> str:
    if like.isupper() and len(like) > 1:
        return word.upper()
    return word[0].upper() + word[1:] if like[0].isupper() else word


def stepped_unit(unit: str, steps: int) -> str:
    """The unit word `steps` rungs along UNITS, keeping its number (singular/plural) and capitalisation:
    ("years", 1) -> "decades", ("Year", -1) -> "Month"."""
    rung = SINGULAR[unit.lower()]
    i = UNITS.index(rung) + steps
    if not 0 <= i < len(UNITS):
        raise ValueError(f"{unit!r}: no unit {steps:+d} rungs away")
    plural = unit.lower() != rung
    return _same_case(PLURAL[UNITS[i]] if plural else UNITS[i], unit)


def nudged_number(number: str, sign: int) -> str:
    """The number moved by one unit in its last written digit, same number of decimals (so the same digit tokens):
    ("1.79", +1) -> "1.80", ("4.05", -1) -> "4.04", ("7", +1) -> "8"."""
    decimals = len(number.split(".", 1)[1]) if "." in number else 0
    new = Decimal(number) + sign * Decimal(1).scaleb(-decimals)
    if new <= 0:
        raise ValueError(f"{number!r} nudged by {sign:+d} is not positive")
    return f"{new:.{decimals}f}"


def horizon_edits(text: str, horizon: str, mode: str, sign: int, which: str = "all",
                  rung: str | None = None) -> list[tuple[int, int, str]]:
    """Character edits (start, end, new text) to the trace's restatements of the stated horizon: the mentions of its
    number in `rung` (default: the horizon's own unit), inside the thinking.
      mode "unit":  the unit one rung up (sign +1) or down (-1): "1.79 years" -> "1.79 decades" / "1.79 months".
                    With rung "decade" and sign -1, "1.79 decades" -> "1.79 years" (a patched trace put back).
      mode "digit": the number's last digit +-1, unit kept: "1.79 years" -> "1.80 years" / "1.78 years" (the sham).
      which: "all", "first" or "last" restatement."""
    number, unit = horizon.split(" ", 1)
    rung = rung or SINGULAR[unit.lower()]
    stop = think_end(text)
    found = [m for m in mentions(text, number) if m.rung == rung and m.end <= stop]
    if which == "first":
        found = found[:1]
    elif which == "last":
        found = found[-1:]
    elif which != "all":
        raise ValueError(f"which must be all, first or last, not {which!r}")
    edits = []
    for m in found:
        if mode == "unit":
            edits.append((m.unit_start, m.end, stepped_unit(m.unit, sign)))
        elif mode == "digit":
            edits.append((m.start, m.start + len(m.number), nudged_number(m.number, sign)))
        else:
            raise ValueError(f"mode must be unit or digit, not {mode!r}")
    return edits


# ------------------------------------------------------------------ token-level splice

@lru_cache(maxsize=None)
def _byte_decoder() -> dict:
    """Byte-level BPE's character -> byte map (GPT-2's bytes_to_unicode, inverted; transformers moved it between
    versions, so it is written out): printable bytes stand for themselves, the rest for chr(256 + n)."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    chars, n = {}, 0
    for b in range(256):
        if b in keep:
            chars[chr(b)] = b
        else:
            chars[chr(256 + n)] = b
            n += 1
    return chars


def token_bytes(tok, ids: list[int]) -> list[bytes]:
    """The UTF-8 bytes each token stands for (byte-level BPE; added tokens such as </think> as their text)."""
    added = {i: t.content for i, t in tok.added_tokens_decoder.items()}
    dec = _byte_decoder()
    out = []
    for i, piece in zip(ids, tok.convert_ids_to_tokens(ids)):
        out.append(added[i].encode() if i in added else bytes(dec[c] for c in piece))
    return out


def splice(tok, ids: list[int], edits: list[tuple[int, int, str]]) -> list[int]:
    """The token ids of the text tok.decode(ids) with the character edits applied (non-overlapping). Tokens that
    overlap no edit keep their ids; each run of overlapping tokens is re-encoded from its edited text."""
    pieces = token_bytes(tok, ids)
    raw = b"".join(pieces)
    text = raw.decode("utf-8")
    if not edits:
        return list(ids)
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    ends = [s + len(p) for s, p in zip(starts, pieces)]
    byte_at = lambda c: len(text[:c].encode())          # noqa: E731
    edits = sorted(edits)
    for (a, b, _), (c, _, _) in zip(edits, edits[1:]):
        if c < b:
            raise ValueError(f"overlapping edits at characters {a}-{b} and {c}")
    # group edits whose token runs overlap, so each run is re-encoded once
    groups = []
    for a, b, new in edits:
        ba, bb = byte_at(a), byte_at(b)
        first = next(k for k in range(len(pieces)) if ends[k] > ba)
        last = next(k for k in range(len(pieces) - 1, -1, -1) if starts[k] < bb)
        if groups and first <= groups[-1]["last"]:
            groups[-1]["last"] = max(groups[-1]["last"], last)
            groups[-1]["edits"].append((ba, bb, new))
        else:
            groups.append({"first": first, "last": last, "edits": [(ba, bb, new)]})
    out, k = [], 0
    for g in groups:
        first, last = g["first"], g["last"]
        # widen until the run's bytes are whole UTF-8 characters (a token can hold part of one)
        while True:
            try:
                raw[starts[first]:ends[last]].decode("utf-8")
                break
            except UnicodeDecodeError:
                first, last = max(0, first - 1), min(len(pieces) - 1, last + 1)
        seg, cut = b"", starts[first]
        for ba, bb, new in g["edits"]:
            seg += raw[cut:ba] + new.encode()
            cut = bb
        seg += raw[cut:ends[last]]
        out += ids[k:first] + tok.encode(seg.decode("utf-8"), add_special_tokens=False)
        k = last + 1
    return out + ids[k:]


# ------------------------------------------------------------------ scoring

def score_rows(rep, items_by_uid: dict, rows: list[dict], edit) -> list[dict]:
    """y and label mass of each row ({uid, sign, ids}: reasoning ids up to the label) teacher-forced under `edit` at
    x = sign (replay_eval.Replayer.score_generated, the patch at the unit token: write span "horizon"). Sign 0 rows and
    edit None score the prompt unedited."""
    out = []
    for sign in sorted({r["sign"] for r in rows}):
        sub = [r for r in rows if r["sign"] == sign]
        items = [items_by_uid[r["uid"]] for r in sub]
        y, mass = rep.score_generated(items, [r["ids"] for r in sub], None if edit is None or sign == 0 else edit,
                                      sign, "horizon")
        out += [{"uid": r["uid"], "sign": sign, "y": float(v), "mass": float(m), "n_ids": len(r["ids"]),
                 "n_edits": r.get("n_edits", 0)} for r, v, m in zip(sub, y, mass)]
    return out
