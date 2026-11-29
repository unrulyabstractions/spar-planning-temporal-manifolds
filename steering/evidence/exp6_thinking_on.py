"""Experiment 6 of PLAN.md: does a donor patch at the horizon tokens survive the reasoning? Thinking on, generation.

    cd steering && .venv/bin/python evidence/exp6_thinking_on.py --model google/gemma-4-31B-it \
        --layer <selected in experiment 3> --out evidence/results/gpu_think

24 high-return verification prompts: the first 12 with l < 0 and the first 12 with l > 0, in bank order, that have a
mirror and a same-side donor, six of each option order per side. Sampled decoding as the full run of 2026-11-22
(the model's own generation config, seed 0; a batch is seeded from the seed and its prompts, so the unsteered and
patched arms of the same prompts draw the same random numbers). Arms, each written to replies.jsonl as it finishes:

  unsteered            the recipients
  donor_prompt         the mirror donor prompts themselves (the text-level ceiling)
  patch:mirror         the mirror donor's activations at the horizon tokens, at --layer, into the recipient
  patch:same           the same-side donor's (the control)

Horizon-token indices are located in the thinking-on model input. The whole reply is kept (reasoning and answer).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from gpu_run import DONORS, PatchEdit, donor_horizon  # noqa: E402
from pbank.answers import parse_choice  # noqa: E402
from pbank.local_model import LocalChatModel, log, resolve_decoding  # noqa: E402
from pbank.provenance import utc_now  # noqa: E402
from steer.hooks import at_prompt, steering  # noqa: E402
from steer.layers import capture  # noqa: E402
from steer.provenance import code_commit  # noqa: E402
from steer.sites import horizon_char_span, locate_horizon  # noqa: E402
import math  # noqa: E402


def build(lcm, bank, per_cell: int) -> list[dict]:
    """per_cell prompts for each (side of the boundary, option order)."""
    cells: dict = {}
    for rec in bank.values():
        if rec["split"] != "verification" or C.rstar(rec) < C.HIGH_RETURN:
            continue
        chat = lcm.chat_text(rec["text"], True)
        site = locate_horizon(lcm.tok, chat, rec["text"], rec["horizon"])
        number, unit = rec["horizon"].split()
        d_far = rec["far"]["delay_years"]
        l = math.log10(float(number) / d_far)
        a, b = horizon_char_span(rec["text"], rec["horizon"])
        donors = {}
        for name in ("mirror", "same"):
            h = donor_horizon(d_far * 10 ** DONORS[name](l), len(site.token_indices) - 1, unit)
            if h is None or h == rec["horizon"]:
                continue
            text = rec["text"][:a] + h + rec["text"][b:]
            dsite = locate_horizon(lcm.tok, lcm.chat_text(text, True), text, h)
            if dsite.decoded.strip() == h and dsite.token_indices == site.token_indices:
                donors[name] = {"horizon": h, "l": math.log10(float(h.split()[0]) / d_far), "text": text}
        if len(donors) < 2 or site.decoded.strip() != rec["horizon"]:
            continue
        cell = cells.setdefault((l > 0, rec["near_first"]), [])
        if len(cell) < per_cell:
            cell.append({"uid": rec["uid"], "text": rec["text"], "labels": rec["labels"], "l": l, "rstar": C.rstar(rec),
                         "far_label": rec["labels"][1] if rec["near_first"] else rec["labels"][0],
                         "horizon": rec["horizon"], "token_indices": site.token_indices, "donors": donors})
    return [it for key in sorted(cells) for it in cells[key]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-cell", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-new", type=int, default=4096)
    p.add_argument("--arms", nargs="+", default=["unsteered", "patch:mirror", "donor_prompt", "patch:same"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--allow-offload", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "replies.jsonl"
    done = {(r["arm"], r["uid"]) for r in C.read_jsonl(out)} if out.exists() else set()
    lcm = LocalChatModel(args.model, allow_offload=args.allow_offload)
    decoding = resolve_decoding("sample", True, args.model, args.temperature, args.top_p, args.top_k, seed=args.seed)
    items = build(lcm, C.bank(), args.per_cell)
    log(f"{len(items)} prompts; layer {args.layer}; decoding {decoding.settings()}; code {code_commit()}")
    (args.out / "meta.json").write_text(json.dumps({
        "started_utc": utc_now(), "code_commit": code_commit(), "model": lcm.describe(), "layer": args.layer,
        "decoding": decoding.settings(), "max_new_tokens": args.max_new, "batch": args.batch,
        "items": [{k: v for k, v in it.items()} for it in items]}, indent=1) + "\n")

    @torch.no_grad()
    def donor_activations(it: dict, name: str) -> torch.Tensor:
        ids = lcm.tok(lcm.chat_text(it["donors"][name]["text"], True), add_special_tokens=False)["input_ids"]
        with capture(lcm.model, [args.layer]) as acts:
            lcm.model(input_ids=torch.tensor([ids], device=lcm.input_device), use_cache=False)
        return acts[args.layer][0, it["token_indices"]].to("cpu")

    for arm in args.arms:
        todo = [it for it in items if (arm, it["uid"]) not in done]
        for k in range(0, len(todo), args.batch):
            group = todo[k:k + args.batch]
            if arm == "donor_prompt":
                replies = lcm.generate([it["donors"]["mirror"]["text"] for it in group], True, args.max_new, decoding)
            elif arm == "unsteered":
                replies = lcm.generate([it["text"] for it in group], True, args.max_new, decoding)
            else:
                name = arm.split(":")[1]                      # patch:<donor>[:last | :number]: which horizon tokens
                part = arm.split(":")[2] if arm.count(":") == 2 else "all"
                rows = []
                for it in group:
                    k = len(it["token_indices"])
                    keep = [k - 1] if part == "last" else list(range(k - 1)) if part == "number" else list(range(k))
                    rows.append({"token_indices": [it["token_indices"][j] for j in keep], "donor": donor_activations(it, name)[keep]})
                with steering(lcm.model, PatchEdit(), 1.0, args.layer, at_prompt([r["token_indices"] for r in rows]), rows=rows):
                    replies = lcm.generate([it["text"] for it in group], True, args.max_new, decoding)
            with open(out, "a") as f:
                for it, r in zip(group, replies):
                    parsed = parse_choice(r.answer, tuple(it["labels"]))
                    chose = None if parsed.label is None else ("far" if parsed.label == it["far_label"] else "near")
                    f.write(json.dumps({"arm": arm, "uid": it["uid"], "l": it["l"], "choice": chose, "status": parsed.status,
                                        "n_generated": r.n_generated, "hit_token_cap": r.hit_token_cap,
                                        "thinking": r.thinking, "answer": r.answer}) + "\n")
                f.flush()
            log(f"{arm}: {min(k + args.batch, len(todo))} of {len(todo)}; last batch {replies[0].seconds * len(group):.0f} s; "
                f"choices {[('far' if parse_choice(r.answer, tuple(it['labels'])).label == it['far_label'] else 'near/none') for it, r in zip(group, replies)]}")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
