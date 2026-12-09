"""Round 4 (SPEC_think_steer4.md): T0's offset-0 verification pairs with the horizon stated without a number.

  banks   write <out>/{implied,vague,open,newborn_age}/prompts.jsonl from T0 (local, no model); --pairs picks the
          T0 pairs: offset0 (default, rounds 4-5), confirmatory (EvalsPreregPhraseSteer.md: every other verification
          pair) or a file of pair ids
  states  the residual stream at the stated phrase's last token and at the prompt's last token, for the probe readout
          (box: needs the model)

Every bank row keeps its T0 uid, pair and options, so each condition pairs item by item with T0 and the no-horizon
twins. Only the CONSTRAINT line changes:
  implied  "... for this time horizon: until your newborn child starts high school." The life event is the rung of
           patching.PHRASE_LADDERS[0] whose rough duration (DURATION_YEARS) keeps T0's answer with a 1.25x margin
           from the far delay (and the near one), nearest to T0's horizon in log; never an end rung, so a patch can
           step one rung either way.
  vague    "... for this time horizon: the short term." (T0 near correct) or "the long term." (far correct)
  open     no limit at all: phrasing A or B by pair (OPEN), far correct (it pays more)
  newborn_age  the implied row's life event as a number: "until your newborn child is 3 years old" (DURATION_YEARS
           of the same rung), the control that separates the newborn frame from the missing number
Run from evaluation/ with PYTHONPATH=.:../steering:../prompt_bank.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

import patching

IMPLIED, VAGUE = patching.PHRASE_LADDERS
# rough durations (years) of the life events, newborn to each; for choosing a rung and for the readout's ordering
DURATION_YEARS = dict(zip(IMPLIED, (0.6, 1.0, 3.0, 5.0, 14.0, 22.0, 30.0, 65.0, 80.0)))
MARGIN = 1.25
TEMPLATE = "CONSTRAINT: You must select the option that provides the greatest benefit for this time horizon: {}."
OPEN = [("no time limit",
         "CONSTRAINT: There is no time limit, so select the option that provides the greatest benefit, "
         "however long it takes."),
        ("open-ended", TEMPLATE.format("open-ended"))]


def with_constraint(text: str, line: str) -> str:
    """The prompt with its one CONSTRAINT line replaced by `line`."""
    lines = text.split("\n")
    at = [i for i, s in enumerate(lines) if s.startswith("CONSTRAINT:")]
    if len(at) != 1:
        raise ValueError(f"expected one CONSTRAINT line, found {len(at)}")
    lines[at[0]] = line
    return "\n".join(lines)


def implied_rung(row: dict) -> str:
    """The interior life-event rung that keeps the T0 row's correct answer, nearest its horizon in log10."""
    near, far = row["near"]["delay_years"], row["far"]["delay_years"]
    if row["correct_option"] == "far":
        keeps = lambda y: y >= MARGIN * far
    else:
        keeps = lambda y: MARGIN * near < y < far / MARGIN
    fits = [p for p in IMPLIED[1:-1] if keeps(DURATION_YEARS[p])]
    if not fits:
        raise ValueError(f"{row['uid']}: no interior life event keeps the answer {row['correct_option']}")
    return min(fits, key=lambda p: abs(math.log10(DURATION_YEARS[p] / row["horizon_years"])))


def restate(row: dict, condition: str, phrase: str, line: str, correct: str, years) -> dict:
    labels = row["labels"]
    near_label, far_label = (labels[0], labels[1]) if row["near_first"] else (labels[1], labels[0])
    return {**row, "text": with_constraint(row["text"], line), "horizon": phrase, "horizon_grid_value": phrase,
            "horizon_unit": None, "horizon_years": years, "rewritten": False,
            "phrasing_id": None, "regime": "near_only" if correct == "near" else "both", "correct_option": correct,
            "correct_label": near_label if correct == "near" else far_label, "horizon_equals_a_delay": False,
            "h_over_far_delay": None if years is None else years / row["far"]["delay_years"], "split": "verification",
            "notes": {"variant": "swap" if row["near_first"] else "base", "twin_id": row["pair_id"],
                      "condition": condition, "t0_horizon": row["horizon"]}}


def condition_rows(t0_rows: list[dict], pairs: list[str]) -> dict:
    """{condition: rows} for the T0 rows of `pairs` (both orders each)."""
    rows = [r for r in t0_rows if r["pair_id"] in pairs and r["split"] == "verification"]
    out = {"implied": [], "vague": [], "open": [], "newborn_age": []}
    for r in rows:
        phrase = implied_rung(r)
        years = DURATION_YEARS[phrase]
        out["implied"].append(restate(r, "implied", phrase, TEMPLATE.format(phrase), r["correct_option"], years))
        phrase = f"{patching.NEWBORN}is {years:g} year{'' if years == 1 else 's'} old"
        out["newborn_age"].append(restate(r, "newborn_age", phrase, TEMPLATE.format(phrase), r["correct_option"],
                                          years))
        phrase = "the short term" if r["correct_option"] == "near" else "the long term"
        out["vague"].append(restate(r, "vague", phrase, TEMPLATE.format(phrase), r["correct_option"], None))
        phrase, line = OPEN[pairs.index(r["pair_id"]) % 2]
        out["open"].append(restate(r, "open", phrase, line, "far", None))
    return out


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p)]


def offset0_pairs(nh_bank: Path) -> list[str]:
    """The pairs of T0's offset 0 (24 pairs), as the no-horizon twins list them."""
    return json.loads((nh_bank / "manifest.json").read_text())["pairs"]


def confirmatory_pairs(t0_rows: list[dict], nh_bank: Path) -> list[str]:
    """The pre-registered pairs (EvalsPreregPhraseSteer.md): every T0 verification pair not in offset 0, bank order."""
    spent = set(offset0_pairs(nh_bank))
    verification = dict.fromkeys(r["pair_id"] for r in t0_rows if r["split"] == "verification")
    return [p for p in verification if p not in spent]


def select_pairs(spec: str, t0_rows: list[dict], nh_bank: Path) -> list[str]:
    """--pairs: "offset0", "confirmatory", or a file of whitespace-separated pair ids."""
    if spec == "offset0":
        return offset0_pairs(nh_bank)
    if spec == "confirmatory":
        return confirmatory_pairs(t0_rows, nh_bank)
    return Path(spec).read_text().split()


def cmd_banks(args) -> None:
    t0_rows = read_jsonl(Path(args.t0_bank) / "prompts.jsonl")
    pairs = select_pairs(args.pairs, t0_rows, Path(args.nh_bank))
    for condition, rows in condition_rows(t0_rows, pairs).items():
        d = Path(args.out) / condition
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "prompts.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{condition}: {len(rows)} rows, phrases {sorted({r['horizon'] for r in rows})}")


def readout_entries(t0_rows: list[dict], nh_rows: list[dict], pairs: list[str]) -> list[dict]:
    """The prompts the probe reads: T0's extraction prompts with a horizon (fit), T0's offset-0 prompts (explicit),
    the same prompts at every implied and vague rung and both open phrasings, and the no-horizon twins (no phrase)."""
    entries = [{"group": "fit", "uid": r["uid"], "text": r["text"], "phrase": r["horizon"],
                "log10_years": math.log10(r["horizon_years"])}
               for r in t0_rows if r["split"] == "extraction" and r["regime"] in ("near_only", "both")]
    base = [r for r in t0_rows if r["pair_id"] in pairs and r["split"] == "verification"]
    entries += [{"group": "explicit", "uid": r["uid"], "text": r["text"], "phrase": r["horizon"],
                 "log10_years": math.log10(r["horizon_years"])} for r in base]
    for r in base:
        for rung, phrase in enumerate(IMPLIED):
            entries.append({"group": "implied", "rung": rung, "uid": r["uid"], "phrase": phrase,
                            "text": with_constraint(r["text"], TEMPLATE.format(phrase)),
                            "log10_years": math.log10(DURATION_YEARS[phrase])})
        for rung, phrase in enumerate(VAGUE):
            entries.append({"group": "vague", "rung": rung, "uid": r["uid"], "phrase": phrase,
                            "text": with_constraint(r["text"], TEMPLATE.format(phrase))})
        for rung, (phrase, line) in enumerate(OPEN):
            entries.append({"group": "open", "rung": rung, "uid": r["uid"], "phrase": phrase,
                            "text": with_constraint(r["text"], line)})
    entries += [{"group": "nh", "uid": r["notes"]["twin_of"], "text": r["text"], "phrase": None}   # T0's uid
                for r in nh_rows if r["pair_id"].removesuffix("-nh") in pairs]
    return entries


def cmd_states(args) -> None:
    import torch
    from tqdm import tqdm
    import replay_eval as rv
    from steer.layers import capture
    pairs = offset0_pairs(Path(args.nh_bank))
    entries = readout_entries(read_jsonl(Path(args.t0_bank) / "prompts.jsonl"),
                              read_jsonl(Path(args.nh_bank) / "prompts.jsonl"), pairs)
    M = rv.Model(args.model)
    rv.set_tf32(True)
    seqs, phrase_at = [], []
    for e in entries:
        chat = M.lcm.chat_text(e["text"], True)
        ids = M.tok(chat, add_special_tokens=False)["input_ids"]
        site = None if e["phrase"] is None else patching.find_horizon(M.tok, chat, e["text"], e["phrase"])
        seqs.append(ids)
        phrase_at.append(-1 if site is None else site.token_indices[-1])
    d = M.model.config.hidden_size
    phrase = {L: np.full((len(seqs), d), np.nan, dtype=np.float32) for L in args.layers}
    last = {L: np.zeros((len(seqs), d), dtype=np.float32) for L in args.layers}
    device = M.model.device
    with rv.weights_in(M.model, "float32"), torch.no_grad():
        for s in tqdm(range(0, len(seqs), args.batch), desc="states"):
            chunk = seqs[s: s + args.batch]
            ids = torch.zeros(len(chunk), max(map(len, chunk)), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, q in enumerate(chunk):
                ids[i, :len(q)], mask[i, :len(q)] = torch.tensor(q), 1
            with capture(M.model, args.layers) as acts:
                M.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False, logits_to_keep=1)
            for i, q in enumerate(chunk):
                for L in args.layers:
                    last[L][s + i] = acts[L][i, len(q) - 1].float().cpu().numpy()
                    if phrase_at[s + i] >= 0:
                        phrase[L][s + i] = acts[L][i, phrase_at[s + i]].float().cpu().numpy()
    meta = [{k: v for k, v in e.items() if k != "text"} for e in entries]
    np.savez_compressed(args.out, meta=json.dumps(meta),
                        **{f"phrase_L{L}": phrase[L].astype(np.float16) for L in args.layers},
                        **{f"last_L{L}": last[L].astype(np.float16) for L in args.layers})
    print(f"states: {len(entries)} prompts, layers {args.layers} -> {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("banks", "states"):
        s = sub.add_parser(name)
        s.add_argument("--t0-bank", required=True)
        s.add_argument("--nh-bank", required=True, help="the no-horizon twins (its manifest lists the 24 pairs)")
        s.add_argument("--out", required=True)
    sub.choices["banks"].add_argument("--pairs", default="offset0",
                                      help="offset0, confirmatory, or a file of pair ids (module docstring)")
    states = sub.choices["states"]
    states.add_argument("--model", default="Qwen/Qwen3-8B")
    states.add_argument("--layers", type=int, nargs="+", default=[8, 16])
    states.add_argument("--batch", type=int, default=16)
    args = p.parse_args(argv)
    {"banks": cmd_banks, "states": cmd_states}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
