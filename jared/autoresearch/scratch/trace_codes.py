"""What the noop reasoning says about the horizon (SPEC_think_steer4.md), coded by regular expressions, per condition.

Per trace: does it reason with present value / interest / inflation (pv), frame the choice as long-term (long) or
as needing money soon (short), hedge on the person's situation (hedge), and which durations it states that are not
one of the two options' delays (own_years: every "N years"/"N-year" with N not a delay, plus N months / 12). Per
condition: the rates, P(far), and for implied phrases the median own duration per life event (the horizon the
reasoning turned the event into).

Usage: trace_codes.py NAME=DIR[:BANK] ...   (DIR holds gencheck/none.jsonl and gencheck/traces/none.s0.jsonl; BANK
the prompts.jsonl the items came from, default DIR/../../banks/NAME or the T0 bank by uid)
"""
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CODES = {
    "pv": r"present value|discount|interest rate|rate of return|annual return|inflation|compound|time value",
    "long": r"long[- ]term|long run|in the future|future needs|retirement|wealth",
    "short": r"short[- ]term|immediate|urgent|liquidity|emergenc|right now|need (the )?money (soon|now)|cash flow",
    "hedge": r"\bassum|depends on|if they need|unless|it depends|without (knowing|more information|specific)",
}
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12, "fifteen": 15, "eighteen": 18, "twenty": 20, "thirty": 30, "forty": 40,
         "fifty": 50, "sixty": 60, "sixty-five": 65}
NUM = r"(\d+(?:\.\d+)?|" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")"
DURATION = re.compile(NUM + r"[\s-]*(years?|months?)\b", re.I)


def value(tok: str) -> float:
    return float(WORDS.get(tok.lower(), tok)) if tok.lower() in WORDS else float(tok)


def own_years(text: str, delays_years: set[float]) -> list[float]:
    """Durations (in years) the reasoning states that are not an option's delay."""
    out = []
    for m in DURATION.finditer(text):
        y = value(m.group(1)) / (12 if m.group(2).lower().startswith("month") else 1)
        if not any(abs(y - d) < 1e-6 for d in delays_years) and y > 0:
            out.append(y)
    return out


def code(name: str, d: Path, bank: dict) -> dict:
    rows = {r["uid"]: r for r in map(json.loads, open(d / "gencheck" / "none.jsonl"))}
    traces = [json.loads(line) for line in open(d / "gencheck" / "traces" / "none.s0.jsonl")]
    per = []
    for t in traces:
        uid = t["uid"]
        b = bank.get(uid) or bank.get(uid.removesuffix("-nh"))
        delays = {b["near"]["delay_years"], b["far"]["delay_years"]}
        text = t["text"].split("</think>")[0]
        rec = {"uid": uid, "phrase": b.get("horizon"), "chose_far": rows[uid].get("chose_far"), "forced": t["forced"],
               "own_years": own_years(text, delays)}
        rec.update({k: re.search(p, text, re.I) is not None for k, p in CODES.items()})
        per.append(rec)
    summary = {"n": len(per), "p_far": sum(bool(r["chose_far"]) for r in per) / len(per),
               "forced": sum(r["forced"] for r in per) / len(per),
               **{k: sum(r[k] for r in per) / len(per) for k in CODES},
               "states_own_duration": sum(bool(r["own_years"]) for r in per) / len(per)}
    for k in CODES:          # P(far) among traces with and without the code
        w = [r for r in per if r[k]]
        wo = [r for r in per if not r[k]]
        summary[f"p_far|{k}"] = (round(sum(bool(r["chose_far"]) for r in w) / len(w), 2) if w else None,
                                 round(sum(bool(r["chose_far"]) for r in wo) / len(wo), 2) if wo else None)
    by_phrase = defaultdict(list)
    for r in per:
        by_phrase[r["phrase"]].append(r)
    summary["by_phrase"] = {
        str(p): {"n": len(rs), "p_far": round(sum(bool(r["chose_far"]) for r in rs) / len(rs), 2),
                 "states_own": round(sum(bool(r["own_years"]) for r in rs) / len(rs), 2),
                 "median_own_years": statistics.median([y for r in rs for y in r["own_years"]])
                 if any(r["own_years"] for r in rs) else None}
        for p, rs in sorted(by_phrase.items(), key=lambda kv: str(kv[0]))}
    return {"name": name, "summary": summary, "items": per}


def main(argv):
    t0 = Path(__file__).resolve().parents[3] / "prompt_bank" / "data"
    out = []
    for arg in argv:
        name, rest = arg.split("=", 1)
        d, _, bank_path = rest.partition(":")
        bank = {}
        for p in ([Path(bank_path)] if bank_path else []) + [t0 / "t0_s0" / "prompts.jsonl"]:
            for r in map(json.loads, open(p)):
                bank.setdefault(r["uid"], r)
        res = code(name, Path(d), bank)
        s = res["summary"]
        print(f"\n## {name}: n {s['n']}, P(far) {s['p_far']:.2f}, forced {s['forced']:.2f}, states own duration "
              f"{s['states_own_duration']:.2f}")
        for k in CODES:
            print(f"  {k:6} {s[k]:.2f}   P(far) with / without: {s[f'p_far|{k}']}")
        if len(s["by_phrase"]) > 1:
            for p, v in s["by_phrase"].items():
                print(f"  {p[-40:]:>40}: {v}")
        out.append(res)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
