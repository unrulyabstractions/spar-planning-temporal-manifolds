"""Does a donor patch at the horizon's tokens survive the reasoning? Thinking on, real generation.

    python steer_horizon_think.py --model google/gemma-4-31B-it --layer 13 --out results/gemma_think

Prompts: high-return verification prompts (implied annual return of at least 10%) that have a mirror and a same-side
donor (steer/donors.py), the first --per-cell in bank order for each combination of side (horizon shorter or longer
than the far option's delay) and option order: 24 prompts at the default 6 per cell. Sampled decoding with the
model's own generation settings and --seed; a batch is seeded from the seed and its prompts, so the unedited and the
patched arm of the same prompts draw the same random numbers.

Arms (--arms), each written to replies.jsonl as its batches finish; a stopped run resumes:

  unsteered                 the prompts as they are
  donor_prompt              the mirror donor prompts themselves: what the text does
  patch:mirror              the mirror donor's activations at the horizon's tokens, at --layer, into the prompt
  patch:same                the same-side donor's (the control)
  patch:<donor>:last        only the last horizon token (the unit); patch:<donor>:number: all but the last

The horizon's tokens are located in the thinking-on model input, which differs from the thinking-off one. The whole
reply is kept, reasoning and answer. A patch edits the prompt's states at one layer only: the reasoning tokens
attend to the edited states above that layer and to the unedited ones below it, so a patch at every horizon token is
not the same as running the donor prompt (tests/test_site_edits.py shows this on a tiny model).

Output: replies.jsonl (one row per arm and prompt: choice, status, token counts, thinking, answer) and meta.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pbank.answers import parse_choice
from pbank.local_model import LocalChatModel, log, resolve_decoding
from pbank.provenance import utc_now
from pbank.records import read_jsonl
from steer.edits import PatchEdit
from steer.hooks import at_prompt, steering
from steer.items import HIGH_RETURN, build_item, rstar
from steer.layers import capture
from steer.provenance import code_commit

HERE = Path(__file__).resolve().parent
KEPT = ("uid", "text", "labels", "l", "rstar", "far_label", "horizon", "token_indices")


def build(lcm, records: list[dict], per_cell: int) -> list[dict]:
    """per_cell prompts for each (side of the boundary, option order), with their mirror and same-side donors."""
    chat_text = lambda text: lcm.chat_text(text, True)
    cells: dict = {}
    for rec in records:
        if rec["split"] != "verification" or rstar(rec) < HIGH_RETURN:
            continue
        item = build_item(lcm.tok, chat_text, rec)
        if not {"mirror", "same"} <= set(item["donors"]):
            continue
        cell = cells.setdefault((item["l"] > 0, rec["near_first"]), [])
        if len(cell) < per_cell:
            cell.append({k: item[k] for k in KEPT} | {"donors": {name: item["donors"][name] for name in ("mirror", "same")}})
    return [it for key in sorted(cells) for it in cells[key]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--bank", type=Path, default=HERE.parent / "prompt_bank" / "data" / "t0_s0")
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
    done = {(r["arm"], r["uid"]) for r in read_jsonl(out)} if out.exists() else set()
    lcm = LocalChatModel(args.model, allow_offload=args.allow_offload)
    decoding = resolve_decoding("sample", True, args.model, args.temperature, args.top_p, args.top_k, seed=args.seed)
    items = build(lcm, read_jsonl(args.bank / "prompts.jsonl"), args.per_cell)
    log(f"{len(items)} prompts; layer {args.layer}; decoding {decoding.settings()}; code {code_commit()}")
    (args.out / "meta.json").write_text(json.dumps({
        "started_utc": utc_now(), "code_commit": code_commit(), "model": lcm.describe(), "layer": args.layer,
        "decoding": decoding.settings(), "max_new_tokens": args.max_new, "batch": args.batch, "items": items}, indent=1) + "\n")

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
                    n = len(it["token_indices"])
                    keep = [n - 1] if part == "last" else list(range(n - 1)) if part == "number" else list(range(n))
                    rows.append({"token_indices": [it["token_indices"][j] for j in keep], "donor": donor_activations(it, name)[keep]})
                with steering(lcm.model, PatchEdit(), 1.0, args.layer, at_prompt([r["token_indices"] for r in rows]), rows=rows):
                    replies = lcm.generate([it["text"] for it in group], True, args.max_new, decoding)
            choices = []
            with open(out, "a") as f:
                for it, r in zip(group, replies):
                    parsed = parse_choice(r.answer, tuple(it["labels"]))
                    chose = None if parsed.label is None else ("far" if parsed.label == it["far_label"] else "near")
                    choices.append(chose)
                    f.write(json.dumps({"arm": arm, "uid": it["uid"], "l": it["l"], "choice": chose, "status": parsed.status,
                                        "n_generated": r.n_generated, "hit_token_cap": r.hit_token_cap,
                                        "thinking": r.thinking, "answer": r.answer}) + "\n")
                f.flush()
            log(f"{arm}: {min(k + args.batch, len(todo))} of {len(todo)}; last batch {replies[0].seconds * len(group):.0f} s; "
                f"choices {choices}")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
