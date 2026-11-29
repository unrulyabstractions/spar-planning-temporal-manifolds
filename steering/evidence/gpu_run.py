"""Experiments 3, 4, 5 and 7 of PLAN.md: donor patches and direction edits at prompt positions, thinking off.

    cd steering && .venv/bin/python evidence/gpu_run.py --model google/gemma-4-31B-it --out evidence/results/gpu_nothink \
        --directions evidence/results/directions_nothink.npz

Stages, in order (each writes its own files under --out and is skipped if they exist, so a stopped run resumes):

  items     the 200 verification prompts and, for each, donor prompts: the same text with another horizon number
            written in the same number of tokens (mirror, same, shiftp, shiftm; see `DONORS`). Audited: every horizon
            decodes back from its tokens, donor and recipient horizons sit at the same token indices.
  base      unsteered greedy generation of the recipients (the baseline of experiment 4). The reply's opening tokens
            before the label ("I choose:") and the label tokens are read from these replies, per label style.
  readout0  the readout y = logit(far label) - logit(near label) after the opening, unsteered: recipients and every
            donor prompt (the text-level ceiling); and the donors' activations at their horizon tokens, every layer.
  exp3      patches: the donor's activations replace the recipient's at the horizon tokens, at one layer.
            mirror at every layer; then the layer is selected on the selection half; then the other arms on a grid of
            layers that includes the selected ones.
  exp4      real generation for the arms of PLAN.md, experiment 4.
  exp5      the choice direction at the last prompt token and the reply's opening tokens.
  exp7      pilot: fitted horizon directions at the horizon tokens, a matched-pair direction, random directions.
  exp8      PLAN2.md: fine strength sweep of the fitted directions at the last horizon token, with random directions.
  exp9      PLAN2.md: the curve by replacement. Every prompt rewritten to 11 target horizons; centroids of the last
            horizon token's activation over the selection half; replace / move / shift arms, shuffled-curve nulls.

--template renders the verification items in another wording (PLAN2.md, experiment 10); the bank is not changed.

Readout rows (readout.jsonl), one per arm: {"exp", "arm", "layer", "x", "where", "y": [one per item, null if the item
has no such donor]}. Items are in items.jsonl order. Everything is flushed as it is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from pbank.answers import parse_choice  # noqa: E402
from pbank.local_model import LocalChatModel, log  # noqa: E402
from pbank.provenance import utc_now  # noqa: E402
from steer.directions import random_directions  # noqa: E402
from steer.edits import ROLE_GENERATED, ROLE_PAD, EditContext, LinearEdit, _per_row  # noqa: E402
from steer.hooks import at_prompt, steering  # noqa: E402
from steer.layers import capture_all, n_layers  # noqa: E402
from steer.provenance import code_commit  # noqa: E402
from steer.sites import horizon_char_span, locate_horizon, locate_label  # noqa: E402

# Donor horizons, as a map from the recipient's l = log10(H/D) to the donor's.
SHIFT = 0.2
DONORS = {
    "mirror": lambda l: -l,                                            # the far option's status flips
    "same": lambda l: math.copysign(abs(l) + SHIFT if abs(l) < 0.25 else abs(l) - SHIFT, l),   # same side: control
    "shiftp": lambda l: l + SHIFT,
    "shiftm": lambda l: l - SHIFT,
}


class PatchEdit:
    """Replace the residual stream at chosen prompt tokens by a donor's: delta = x * (donor - h) there, 0 elsewhere.

    ctx.rows[i] = {"token_indices": [...], "donor": tensor [len(token_indices), d]} for the layer being edited.
    x = 1 is the full patch. Use with positions=at_prompt(token_indices), which edits the same tokens.
    """
    kind = "patch"

    def __init__(self, dtype=torch.float32):
        self.dtype = dtype

    def delta(self, h: torch.Tensor, x, ctx: EditContext) -> torch.Tensor:
        out = torch.zeros(h.shape, dtype=self.dtype, device=h.device)
        if int(ctx.position[0, 0]) != 0:            # only the pass that holds the prompt
            return out
        pads = (ctx.role == ROLE_PAD).sum(1).tolist()
        scale = _per_row(x, h.shape[0], h.device, self.dtype)[:, 0, 0]
        for i, row in enumerate(ctx.rows):
            if row["token_indices"]:
                pos = [pads[i] + k for k in row["token_indices"]]
                out[i, pos] = scale[i] * (row["donor"].to(h.device, self.dtype) - h[i, pos].to(self.dtype))
        return out


class RowEdit:
    """A per-prompt edit at chosen prompt tokens. ctx.rows[i] = {"token_indices": [...], "vec": tensor [d]}.

    mode "add":      delta = x * vec
    mode "subspace": delta = x * B^T B (vec - h), B [k, d] orthonormal rows: only the coordinates in span(B) are
                     replaced by vec's; the part of h orthogonal to B is kept.
    """
    kind = "row"

    def __init__(self, mode: str, basis: torch.Tensor | None = None, dtype=torch.float32):
        assert mode in ("add", "subspace") and (mode == "add") == (basis is None)
        self.mode, self.basis, self.dtype = mode, basis, dtype

    def delta(self, h: torch.Tensor, x, ctx: EditContext) -> torch.Tensor:
        out = torch.zeros(h.shape, dtype=self.dtype, device=h.device)
        if int(ctx.position[0, 0]) != 0:            # only the pass that holds the prompt
            return out
        pads = (ctx.role == ROLE_PAD).sum(1).tolist()
        scale = _per_row(x, h.shape[0], h.device, self.dtype)[:, 0, 0]
        B = None if self.basis is None else self.basis.to(h.device, self.dtype)
        for i, row in enumerate(ctx.rows):
            pos = [pads[i] + k for k in row["token_indices"]]
            v = row["vec"].to(h.device, self.dtype)
            if self.mode == "add":
                out[i, pos] = scale[i] * v
            else:
                out[i, pos] = scale[i] * ((v - h[i, pos].to(self.dtype)) @ B.T) @ B
        return out


TEMPLATES = ("bank", "prose", "prose_first")
_HORIZON_MARK = "within the next "


def render(rec: dict, template: str) -> str:
    """The prompt text of a bank record in `template` (PLAN2.md, experiment 10). "bank" is the record's own text."""
    if template == "bank":
        return rec["text"]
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


def locate_span(tok, chat: str, text: str, start: int, end: int) -> tuple[list[int], str, int]:
    """Token indices in `chat` (the model input) overlapping characters [start, end) of `text`, their decoded string,
    and the input's token count. The same rule as steer.sites.locate_horizon, for a span given by the caller."""
    if chat.count(text) != 1:
        raise ValueError(f"the prompt text appears {chat.count(text)} times in the model input, not once")
    base = chat.index(text)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    idx = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if a < base + end and b > base + start]
    if not idx or idx != list(range(idx[0], idx[-1] + 1)):
        raise ValueError(f"the span's tokens are not one contiguous run: {idx}")
    return idx, tok.decode([enc["input_ids"][k] for k in idx]), len(enc["input_ids"])


def from_prompt_end(ctx: EditContext) -> torch.Tensor:
    """positions: the last prompt token and every token after it (the reply's opening), in a replay pass."""
    gen = ctx.role == ROLE_GENERATED
    return ctx.position >= int(ctx.position[gen].min()) - 1


# ---- items and donors ----------------------------------------------------------------------------------------------

def donor_horizon(value: float, n_number_tokens: int, unit: str) -> str | None:
    """`value` written with exactly n_number_tokens digit-or-point tokens (each digit and the point is one token),
    e.g. 8.95 in 4 tokens -> "8.95", 27.93 in 4 -> "27.9". None if that needs fewer than one or more than three
    decimals."""
    decimals = n_number_tokens - 1 - len(str(int(value)))
    if not 1 <= decimals <= 3:
        return None
    return f"{value:.{decimals}f} {unit}"


def build_items(lcm, bank: dict, limit: int | None, template: str = "bank", donor_fallback: bool = False) -> list[dict]:
    """template "bank" with donor_fallback False is the path of PLAN.md's runs, unchanged. Otherwise the text is
    rendered by `render` and the horizon is located by `locate_span`; with donor_fallback a donor horizon that does
    not tokenize to the recipient's token count at the computed number of decimals is tried at 1, 2 and 3 decimals
    (tokenizers that do not write one token per digit)."""
    items = []
    recs = [r for r in bank.values() if r["split"] == "verification"][:limit]
    plain = template == "bank" and not donor_fallback

    def site_of(text, horizon):
        a, b = horizon_span(text, horizon, template)
        idx, decoded, n_in = locate_span(lcm.tok, lcm.chat_text(text, False), text, a, b)
        return idx, decoded, n_in

    for rec in recs:
        if not plain:
            items.append(_build_item(lcm, rec, render(rec, template), template, site_of, donor_fallback))
            continue
        chat = lcm.chat_text(rec["text"], False)
        site = locate_horizon(lcm.tok, chat, rec["text"], rec["horizon"])
        if site.decoded.strip() != rec["horizon"]:
            raise SystemExit(f"{rec['uid']}: horizon tokens {site.tokens} do not decode to {rec['horizon']!r}")
        number, unit = rec["horizon"].split()
        d_far = rec["far"]["delay_years"]
        l = math.log10(float(number) / d_far)
        item = {"uid": rec["uid"], "pair_id": rec["pair_id"], "near_first": rec["near_first"], "labels": rec["labels"],
                "far_label": rec["labels"][1] if rec["near_first"] else rec["labels"][0],
                "regime": rec["regime"], "rstar": C.rstar(rec), "l": l, "l_bank": C.log_ratio(rec),
                "horizon": rec["horizon"], "token_indices": site.token_indices, "n_input_tokens": site.n_input_tokens,
                "selection_half": C.selection_half(rec), "donors": {}, "d_far": d_far, "unit": unit}
        a, b = horizon_char_span(rec["text"], rec["horizon"])
        item["span"] = [a, b]
        for name, f in DONORS.items():
            h = donor_horizon(d_far * 10 ** f(l), len(site.token_indices) - 1, unit)
            if h is None or h == rec["horizon"]:
                continue
            text = rec["text"][:a] + h + rec["text"][b:]
            dsite = locate_horizon(lcm.tok, lcm.chat_text(text, False), text, h)
            if dsite.decoded.strip() != h or dsite.token_indices != site.token_indices:
                continue
            item["donors"][name] = {"horizon": h, "l": math.log10(float(h.split()[0]) / d_far), "text": text}
        item["text"] = rec["text"]
        items.append(item)
    return items


def _build_item(lcm, rec: dict, text: str, template: str, site_of, donor_fallback: bool) -> dict:
    idx, decoded, n_in = site_of(text, rec["horizon"])
    if decoded.strip() != rec["horizon"]:
        raise SystemExit(f"{rec['uid']}: horizon tokens decode to {decoded!r}, not {rec['horizon']!r}")
    number, unit = rec["horizon"].split()
    d_far = rec["far"]["delay_years"]
    l = math.log10(float(number) / d_far)
    a, b = horizon_span(text, rec["horizon"], template)
    item = {"uid": rec["uid"], "pair_id": rec["pair_id"], "near_first": rec["near_first"], "labels": rec["labels"],
            "far_label": rec["labels"][1] if rec["near_first"] else rec["labels"][0],
            "regime": rec["regime"], "rstar": C.rstar(rec), "l": l, "l_bank": C.log_ratio(rec),
            "horizon": rec["horizon"], "token_indices": idx, "n_input_tokens": n_in,
            "selection_half": C.selection_half(rec), "donors": {}, "d_far": d_far, "unit": unit, "span": [a, b],
            "phrasing_id": rec.get("phrasing_id")}
    for name, f in DONORS.items():
        value = d_far * 10 ** f(l)
        first = donor_horizon(value, len(idx) - 1, unit)
        cands = [first] if first else []
        if donor_fallback:
            cands += [h for h in (f"{value:.{dec}f} {unit}" for dec in (1, 2, 3)) if h != first]
        for h in cands:
            if h == rec["horizon"]:
                continue
            dtext = text[:a] + h + text[b:]
            didx, ddecoded, _ = site_of(dtext, h)
            if ddecoded.strip() == h and didx == idx:
                item["donors"][name] = {"horizon": h, "l": math.log10(float(h.split()[0]) / d_far), "text": dtext}
                break
    item["text"] = text
    return item


# ---- passes --------------------------------------------------------------------------------------------------------

class Runner:
    def __init__(self, lcm: LocalChatModel, batch: int):
        self.lcm, self.model, self.tok, self.batch = lcm, lcm.model, lcm.tok, batch
        self.openings: dict[str, list[int]] = {}
        self.label_ids: dict[str, dict[str, int]] = {}
        self.n_passes = 0
        self.t0 = time.time()

    def chat_ids(self, text: str) -> list[int]:
        return self.tok(self.lcm.chat_text(text, False), add_special_tokens=False)["input_ids"]

    def batches(self, items: list[dict], which: list[int]):
        """Indices grouped by label style (the opening differs), then cut into batches."""
        by_style: dict[str, list[int]] = {}
        for n in which:
            by_style.setdefault("/".join(items[n]["labels"]), []).append(n)
        for style, ns in by_style.items():
            for k in range(0, len(ns), self.batch):
                yield style, ns[k:k + self.batch]

    @torch.no_grad()
    def forward(self, texts: list[str], style: str, far_labels: list[str], labels: list[list[str]],
                edit=None, x=1.0, layer=None, positions=None, rows=None, capture: list[list[int]] | None = None):
        """One padded pass over model input + opening. Returns y [batch] (float) and, if `capture` (token indices per
        row) is given, the activations there at every layer: [batch, n_layers + 1, max tokens, d] in the model's
        dtype (rows with fewer tokens are zero-padded at the end)."""
        opening = self.openings[style]
        seqs = [self.chat_ids(t) + opening for t in texts]
        T = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (T - len(s)) + s for s in seqs], device=self.lcm.input_device)
        am = torch.tensor([[0] * (T - len(s)) + [1] * len(s) for s in seqs], device=self.lcm.input_device)
        prompt_len = T - len(opening)

        def call():
            try:
                return self.model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1).logits[:, -1]
            except TypeError:
                return self.model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1]

        acts_out = None
        if capture is not None:
            with capture_all(self.model) as acts:
                logits = call()
            L = n_layers(self.model)
            width = max(map(len, capture))
            acts_out = torch.zeros(len(texts), L + 1, width, acts[1].shape[-1], dtype=acts[1].dtype)
            for i, idx in enumerate(capture):
                pos = [T - len(seqs[i]) + k for k in idx]
                for layer_ in range(L + 1):
                    acts_out[i, layer_, :len(idx)] = acts[layer_][i, pos].to("cpu")
        elif edit is None:
            logits = call()
        else:
            with steering(self.model, edit, x, layer, positions, rows=rows, prompt_len=prompt_len):
                logits = call()
        self.n_passes += len(texts)
        logits = logits.float()
        y = [float(logits[i, self.label_ids[style][far]] - logits[i, self.label_ids[style][next(q for q in labs if q != far)]])
             for i, (far, labs) in enumerate(zip(far_labels, labels))]
        return y, acts_out

    def readout(self, items: list[dict], which: list[int], text_of=lambda it: it["text"], make_edit=None):
        """y per item index in `which`. make_edit(style, ns) -> dict(edit, x, layer, positions, rows) or None."""
        out = {}
        for style, ns in self.batches(items, which):
            kw = make_edit(style, ns) if make_edit else {}
            y, _ = self.forward([text_of(items[n]) for n in ns], style, [items[n]["far_label"] for n in ns],
                                [items[n]["labels"] for n in ns], **kw)
            out.update(zip(ns, y))
        return out

    def generate(self, items: list[dict], which: list[int], max_new: int, gen_batch: int, make_edit=None,
                 text_of=lambda it: it["text"]) -> dict[int, dict]:
        out = {}
        for k in range(0, len(which), gen_batch):
            ns = which[k:k + gen_batch]
            texts = [text_of(items[n]) for n in ns]
            kw = make_edit(None, ns) if make_edit else None
            if kw:
                with steering(self.model, kw["edit"], kw["x"], kw["layer"], kw["positions"], rows=kw["rows"]):
                    replies = self.lcm.generate(texts, thinking=False, max_new_tokens=max_new)
            else:
                replies = self.lcm.generate(texts, thinking=False, max_new_tokens=max_new)
            for n, r in zip(ns, replies):
                parsed = parse_choice(r.answer, tuple(items[n]["labels"]))
                chose = None if parsed.label is None else ("far" if parsed.label == items[n]["far_label"] else "near")
                out[n] = {"answer": r.answer, "choice": chose, "status": parsed.status, "n_generated": r.n_generated,
                          "generated_ids": r.generated_ids}
        return out

    def rate(self) -> str:
        return f"{self.n_passes} prompt passes, {time.time() - self.t0:.0f} s"


def write_row(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def as_list(d: dict[int, float], n: int) -> list:
    return [d.get(k) for k in range(n)]


def far_share(y: list, keep: list[bool]) -> float:
    v = [q > 0 for q, k in zip(y, keep) if k and q is not None]
    return float(np.mean(v)) if v else float("nan")


# ---- main ----------------------------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--directions", type=Path, help="directions_nothink.npz from exp1_directions.py (experiments 5, 7)")
    p.add_argument("--batch", type=int, default=50, help="prompts per readout pass")
    p.add_argument("--gen-batch", type=int, default=32)
    p.add_argument("--max-new", type=int, default=80)
    p.add_argument("--limit", type=int, help="only the first N verification prompts (smoke tests)")
    p.add_argument("--layer-step", type=int, default=4, help="grid of layers for the arms other than mirror")
    p.add_argument("--stages", nargs="+", default=["exp3", "exp4", "exp5", "exp7"])
    p.add_argument("--pilot-layers", type=int, nargs="+",
                   help="experiment 7: the layers to try (default: the selected layer and the one 6 below it)")
    p.add_argument("--extra-gen-layers", type=int, nargs="+", default=[],
                   help="experiment 4: also generate the mirror, same and shift patches at these layers")
    p.add_argument("--min-opening-share", type=float, default=0.9,
                   help="refuse to read out unless one opening is written in this share of a label style's replies")
    p.add_argument("--allow-offload", action="store_true")
    p.add_argument("--template", choices=TEMPLATES, default="bank", help="PLAN2.md, experiment 10")
    p.add_argument("--donor-fallback", action="store_true",
                   help="try 1 to 3 decimals for a donor horizon (tokenizers without one token per digit)")
    p.add_argument("--layers89", type=int, nargs="+", default=[20, 26], help="layers of experiments 8 and 9")
    p.add_argument("--meta-out", default="meta.json", help="file name under --out for this process's meta")
    p.add_argument("--layers12", type=int, nargs="+", default=[1, 8, 13, 16, 20, 24, 26, 28], help="layers of experiment 12")
    p.add_argument("--exp9-tag", default="9", help="experiment label of the exp9 rows and files (PLAN2.md, amendment 1)")
    p.add_argument("--exp9-drop-zero", action="store_true", help="exp9: leave out the target l_t = 0 (horizon = far delay)")
    p.add_argument("--exp9-extra", action="store_true",
                   help="exp9: the arms of PLAN2.md round 4 (interpolated and straight-line replacements, subspace sizes)")
    p.add_argument("--exp9-controls", type=int, nargs="*",
                   help="exp9: the controls of PLAN2.md round 5 for the displacement arm, at these layers")
    p.add_argument("--exp9-absolute", action="store_true",
                   help="exp9: targets are absolute horizons, log10(years) from -0.2 to 2.2, not multiples of the far delay")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    readout_path = args.out / "readout.jsonl"
    done = {(r["exp"], r["arm"], r["layer"], r["x"], r["where"]) for r in C.read_jsonl(readout_path)} \
        if readout_path.exists() else set()
    bank = C.bank()
    lcm = LocalChatModel(args.model, allow_offload=args.allow_offload)
    run = Runner(lcm, args.batch)
    L = n_layers(lcm.model)
    layers = list(range(1, L))
    meta = {"started_utc": utc_now(), "code_commit": code_commit(), "model": lcm.describe(), "args": {k: str(v) for k, v in vars(args).items()},
            "n_layers": L, "shift": SHIFT}
    log(f"{args.model}: {L} blocks; code {meta['code_commit']}")

    # -- items
    items = build_items(lcm, bank, args.limit, args.template, args.donor_fallback)
    N = len(items)
    all_n = list(range(N))
    counts = Counter(name for it in items for name in it["donors"])
    log(f"items: {N} verification prompts; donors with the same token count: {dict(counts)}; "
        f"horizon tokens per prompt {dict(sorted(Counter(len(it['token_indices']) for it in items).items()))}")
    with open(args.out / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    high = [it["rstar"] >= C.HIGH_RETURN for it in items]
    sel = [it["selection_half"] for it in items]

    # -- base: unsteered generation; the reply's opening and the label tokens
    base_path = args.out / "generation.jsonl"
    gens = {(r["arm"], r["layer"]): r for r in C.read_jsonl(base_path)} if base_path.exists() else {}
    if ("unsteered", None) not in gens:
        g = run.generate(items, all_n, args.max_new, args.gen_batch)
        gens[("unsteered", None)] = {"arm": "unsteered", "layer": None, "replies": as_list(g, N)}
        write_row(base_path, gens[("unsteered", None)])
    base = gens[("unsteered", None)]["replies"]
    openings, label_tok = {}, {}
    for it, r in zip(items, base):
        site = locate_label(lcm.tok, r["generated_ids"], tuple(it["labels"]), False) if r["choice"] else None
        if site is None:
            continue
        style = "/".join(it["labels"])
        openings.setdefault(style, Counter())[tuple(r["generated_ids"][:site.label_index])] += 1
        chosen = it["far_label"] if r["choice"] == "far" else next(q for q in it["labels"] if q != it["far_label"])
        label_tok.setdefault(style, {}).setdefault(chosen, Counter())[r["generated_ids"][site.label_index]] += 1
    for style, c in openings.items():
        ids, n = c.most_common(1)[0]
        run.openings[style] = list(ids)
        run.label_ids[style] = {lab: cc.most_common(1)[0][0] for lab, cc in label_tok[style].items()}
        for lab in style.split("/"):            # a label no reply chose: its token is the other's with the character swapped
            if lab not in run.label_ids[style]:
                seen_lab, seen_id = next(iter(run.label_ids[style].items()))
                swapped = lcm.tok(lcm.tok.decode([seen_id]).replace(seen_lab[0], lab[0]), add_special_tokens=False)["input_ids"]
                if len(swapped) == 1:
                    run.label_ids[style][lab] = swapped[0]
                    log(f"  {style}: no reply chose {lab}; its token is derived by swapping the character")
        log(f"opening for {style}: {[lcm.tok.decode([i]) for i in ids]} in {n} of {sum(c.values())} parsed replies; "
            f"label tokens { {lab: lcm.tok.decode([i]) for lab, i in run.label_ids[style].items()} } "
            f"(counts { {lab: dict(cc) for lab, cc in label_tok[style].items()} })")
        if n < args.min_opening_share * sum(c.values()) or len(run.label_ids[style]) != 2:
            raise SystemExit(f"{style}: no single opening in enough replies, or a label never chosen; cannot read out")
    meta["openings"] = {s: v for s, v in run.openings.items()}
    meta["label_ids"] = run.label_ids
    log(f"base: {sum(r['choice'] is not None for r in base)} of {N} parsed; far {sum(r['choice'] == 'far' for r in base)}")

    # -- readout0: unsteered y for recipients and donor prompts, and the donors' horizon-token activations
    def captured(text_of, which):
        ys, acts = {}, {}
        for style, ns in run.batches(items, which):
            y, a = run.forward([text_of(items[n]) for n in ns], style, [items[n]["far_label"] for n in ns],
                               [items[n]["labels"] for n in ns], capture=[items[n]["token_indices"] for n in ns])
            for k, n in enumerate(ns):
                ys[n], acts[n] = y[k], a[k]
        return ys, acts

    y0, acts0 = captured(lambda it: it["text"], all_n)
    if ("0", "unsteered", None, 0.0, "") not in done:
        write_row(readout_path, {"exp": "0", "arm": "unsteered", "layer": None, "x": 0.0, "where": "", "y": as_list(y0, N)})
    if args.meta_out != "meta.json":          # a later process on another machine: keep its own unsteered readout
        tag = "unsteered:" + Path(args.meta_out).stem
        if ("0", tag, None, 0.0, "") not in done:
            write_row(readout_path, {"exp": "0", "arm": tag, "layer": None, "x": 0.0, "where": "", "y": as_list(y0, N)})
    donor_acts, donor_y = {}, {}
    for name in DONORS:
        which = [n for n in all_n if name in items[n]["donors"]]
        donor_y[name], donor_acts[name] = captured(lambda it, name=name: it["donors"][name]["text"], which)
        if ("0", f"donor_prompt:{name}", None, 0.0, "") not in done:
            write_row(readout_path, {"exp": "0", "arm": f"donor_prompt:{name}", "layer": None, "x": 0.0, "where": "",
                                     "y": as_list(donor_y[name], N)})
    donor_acts["self"] = acts0
    agree = [(y0[n] > 0) == (base[n]["choice"] == "far") for n in all_n if base[n]["choice"]]
    log(f"readout0: unsteered readout agrees with the generated choice on {sum(agree)} of {len(agree)}; "
        f"far share by readout {far_share(as_list(y0, N), [True] * N):.3f}; {run.rate()}")
    # padding check: a batch-of-one pass without padding against the padded batch
    diffs = []
    for n in all_n[:6]:
        style = "/".join(items[n]["labels"])
        y1, _ = run.forward([items[n]["text"]], style, [items[n]["far_label"]], [items[n]["labels"]])
        diffs.append(abs(y1[0] - y0[n]))
    log(f"padding check: |y(batch of 1) - y(padded batch)| on 6 prompts: max {max(diffs):.3f}, values {[round(d, 3) for d in diffs]}")
    meta["padding_check_max_abs_diff"] = max(diffs)

    def patch(name: str, layer: int, tokens: str = "all", x: float = 1.0):
        def make(style, ns):
            rows = []
            for n in ns:
                idx = items[n]["token_indices"]
                keep = list(range(len(idx))) if tokens == "all" else [len(idx) - 1] if tokens == "last" else list(range(len(idx) - 1))
                rows.append({"token_indices": [idx[k] for k in keep], "donor": donor_acts[name][n][layer, keep]})
            return {"edit": PatchEdit(), "x": x, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]),
                    "rows": rows}
        return make

    def run_arm(exp, arm, layer, x, where, which, make_edit):
        key = (exp, arm, layer, x, where)
        if key in done:
            return None
        y = as_list(run.readout(items, which, make_edit=make_edit), N)
        write_row(readout_path, {"exp": exp, "arm": arm, "layer": layer, "x": x, "where": where, "y": y})
        done.add(key)
        return y

    def rows_of(exp):
        return [r for r in C.read_jsonl(readout_path) if r["exp"] == exp]

    # -- exp3
    if "exp3" in args.stages:
        has = {name: [n for n in all_n if name in items[n]["donors"]] for name in DONORS}
        for layer in (layers[0], layers[len(layers) // 2]):            # self-patch: must change nothing
            y = run.readout(items, all_n, make_edit=patch("self", layer))
            worst = max(abs(y[n] - y0[n]) for n in all_n)
            log(f"exp3 self-patch at layer {layer}: max |change in y| {worst:.4f}")
            if worst > 0.5:        # 0 is expected; a bf16 step of the logits is about 0.125
                raise SystemExit("self-patch changed the readout: the patch or its positions are wrong")
        for layer in layers:
            y = run_arm("3", "mirror", layer, 1.0, "all", has["mirror"], patch("mirror", layer))
            if y is not None and (layer % 5 == 0 or layer == layers[-1]):
                log(f"  exp3 mirror layer {layer}: far share by readout {far_share(y, high):.3f} on high-return; {run.rate()}")

        def flip_share(row, keep):
            """Among items in `keep` whose donor prompt itself reads the other way: share whose patched readout has
            the donor prompt's sign."""
            ok = [n for n in all_n if keep[n] and row["y"][n] is not None and (donor_y["mirror"][n] > 0) != (y0[n] > 0)]
            return float(np.mean([(row["y"][n] > 0) == (donor_y["mirror"][n] > 0) for n in ok])) if ok else float("nan"), len(ok)

        mirror = {r["layer"]: r for r in rows_of("3") if r["arm"] == "mirror" and r["where"] == "all"}
        keep_sel = [h and s for h, s in zip(high, sel)]
        prof = {layer: flip_share(mirror[layer], keep_sel)[0] for layer in layers}
        if all(math.isnan(v) for v in prof.values()):       # no prompt whose donor reads the other way (a smoke test)
            log("exp3: NO selection-half item has a mirror donor that reads the other way; taking the middle layer")
            prof = {layer: (1.0 if layer == layers[len(layers) // 2] else 0.0) for layer in layers}
        best = max(prof.values())
        l_star = min(layer for layer in layers if prof[layer] == best)
        window = [layer for layer in layers if prof[layer] >= 0.9 * best]
        l_late = max(window)
        later = [layer for layer in layers if layer > l_star]
        l_partial = min(later, key=lambda layer: abs(prof[layer] - 0.5 * best)) if later else l_star
        meta["exp3"] = {"selected_layer": l_star, "late_layer": l_late, "partial_layer": l_partial,
                        "selection_profile": prof, "n_selection_items": flip_share(mirror[l_star], keep_sel)[1]}
        log(f"exp3: selected layer {l_star} (flip share {best:.3f} on the selection half, n={meta['exp3']['n_selection_items']}); "
            f"late edge of the 90% window {l_late}; partial layer {l_partial} ({prof[l_partial]:.3f})")
        log("exp3 mirror profile, selection half: " + " ".join(f"{layer}:{prof[layer]:.2f}" for layer in layers))
        grid = sorted(set(range(args.layer_step, L, args.layer_step)) | {l_star, l_late, l_partial} | set(args.extra_gen_layers))
        for layer in grid:
            for name in ("same", "shiftp", "shiftm"):
                run_arm("3", name, layer, 1.0, "all", has[name], patch(name, layer))
            for tokens in ("last", "number"):
                run_arm("3", "mirror", layer, 1.0, tokens, has["mirror"], patch("mirror", layer, tokens))
        for xx in (0.25, 0.5, 0.75):                                   # partial patches at the selected layer
            run_arm("3", "mirror", l_star, xx, "all", has["mirror"], patch("mirror", l_star, x=xx))
        log(f"exp3 done; {run.rate()}")
        (args.out / args.meta_out).write_text(json.dumps(meta, indent=1) + "\n")
    else:
        meta["exp3"] = json.loads((args.out / "meta.json").read_text())["exp3"]
    l_star, l_late, l_partial = (meta["exp3"][k] for k in ("selected_layer", "late_layer", "partial_layer"))

    # -- exp4: generation
    if "exp4" in args.stages:
        arms = [(name, l_star) for name in ("mirror", "same", "shiftp", "shiftm")]
        arms += [("mirror", layer) for layer in dict.fromkeys((l_partial, l_late)) if layer != l_star]
        arms += [(name, layer) for layer in args.extra_gen_layers for name in ("mirror", "same", "shiftp", "shiftm")
                 if (name, layer) not in arms]
        for name, layer in arms:
            if (name, layer) in gens:
                continue
            which = [n for n in all_n if name in items[n]["donors"]]
            g = run.generate(items, which, args.max_new, args.gen_batch, make_edit=patch(name, layer))
            gens[(name, layer)] = {"arm": name, "layer": layer, "replies": as_list(g, N)}
            write_row(base_path, gens[(name, layer)])
            row = next(r for r in rows_of("3") if r["arm"] == name and r["layer"] == layer and r["where"] == "all" and r["x"] == 1.0)
            both = [n for n in which if g[n]["choice"]]
            same = sum((row["y"][n] > 0) == (g[n]["choice"] == "far") for n in both)
            log(f"exp4 {name} at layer {layer}: parsed {len(both)} of {len(which)}; generated choice equals the readout's "
                f"sign on {same} of {len(both)}; far share generated {np.mean([g[n]['choice'] == 'far' for n in both]):.3f}")
        # the donor prompts themselves, generated: the text-level ceiling for the mirror arm
        if ("donor_prompt:mirror", None) not in gens:
            which = [n for n in all_n if "mirror" in items[n]["donors"]]
            g = run.generate(items, which, args.max_new, args.gen_batch, text_of=lambda it: it["donors"]["mirror"]["text"])
            gens[("donor_prompt:mirror", None)] = {"arm": "donor_prompt:mirror", "layer": None, "replies": as_list(g, N)}
            write_row(base_path, gens[("donor_prompt:mirror", None)])
        log(f"exp4 done; {run.rate()}")

    dirs = np.load(args.directions) if args.directions else None
    dmeta = json.loads(args.directions.with_suffix(".json").read_text()) if args.directions else None
    if dirs is not None:
        meta["directions_sha256"] = hashlib.sha256(args.directions.read_bytes()).hexdigest()

    def linear(site: str, layer: int, name: str, positions_for):
        v = dirs[f"{site}/L{layer:02d}/{name}"].astype(np.float64)
        edit = LinearEdit(v / np.linalg.norm(v), dmeta[f"{site}/L{layer:02d}"]["typical_norm"])
        return lambda x: (lambda style, ns: {"edit": edit, "x": x, "layer": layer, "positions": positions_for(ns), "rows": None})

    def horizon_positions(tokens: str):
        return lambda ns: at_prompt([items[n]["token_indices"] if tokens == "all" else items[n]["token_indices"][-1:] for n in ns])

    # -- exp5: the choice direction from the last prompt token on
    if "exp5" in args.stages and dirs is not None:
        for layer in [q for q in (20, 26, 32, 38, 44) if q < L]:
            arm = linear("prompt_end", layer, "choice", lambda ns: from_prompt_end)
            for s in (0.05, 0.1, 0.2, 0.4):
                for x in (s, -s):
                    run_arm("5", "choice", layer, x, "prompt_end+", all_n, arm(x))
            log(f"  exp5 choice at layer {layer} done; {run.rate()}")

    # -- exp7: pilot of direction steering at the horizon tokens
    if "exp7" in args.stages and dirs is not None:
        pilot_layers = args.pilot_layers or list(dict.fromkeys(q for q in (l_star, max(1, l_star - 6)) if q < L))
        strengths = (0.1, 0.2, 0.4, 0.8)
        for layer in pilot_layers:
            for name in ("caa", "probe", "probe_adj"):
                for tokens in ("last", "all"):
                    arm = linear("horizon_last", layer, name, horizon_positions(tokens))
                    for s in strengths:
                        for x in (s, -s):
                            run_arm("7", name, layer, x, tokens, all_n, arm(x))
            # matched-pair direction: the mean, over selection-half prompts, of (shift+ donor - shift- donor) / 2 at
            # the last horizon token: what a +0.2 decade change of the horizon does there, on average. x = 1 adds it.
            pairs = [n for n in all_n if sel[n] and "shiftp" in items[n]["donors"] and "shiftm" in items[n]["donors"]]
            v = torch.stack([(donor_acts["shiftp"][n][layer, len(items[n]["token_indices"]) - 1].float()
                              - donor_acts["shiftm"][n][layer, len(items[n]["token_indices"]) - 1].float()) / 2 for n in pairs]).mean(0).numpy()
            size = float(np.linalg.norm(v))
            cos = {name: float(v @ dirs[f"horizon_last/L{layer:02d}/{name}"] / size) for name in ("caa", "probe", "probe_adj", "choice")}
            meta.setdefault("exp7", {})[f"pair_diff_L{layer}"] = {
                "n_pairs": len(pairs), "norm": size, "typical_norm": dmeta[f"horizon_last/L{layer:02d}"]["typical_norm"],
                "cosine_with": cos}
            log(f"  exp7 layer {layer}: matched-pair direction from {len(pairs)} prompts, norm {size:.2f} "
                f"(typical norm {dmeta[f'horizon_last/L{layer:02d}']['typical_norm']:.1f}); cosines {cos}")
            pd = LinearEdit(v / size, size)
            for tokens in ("last", "all"):
                for s in (0.5, 1.0, 2.0, 4.0):
                    for x in (s, -s):
                        run_arm("7", "pair_diff", layer, x, tokens, all_n,
                                lambda style, ns, x=x, tokens=tokens: {"edit": pd, "x": x, "layer": layer,
                                                                        "positions": horizon_positions(tokens)(ns), "rows": None})
            log(f"  exp7 fitted arms at layer {layer} done; {run.rate()}")
        # the fitted arm with the largest effect on the selection half, and 19 random directions of its size there
        keep_sel = [h and s for h, s in zip(high, sel)]
        rows7 = [r for r in rows_of("7") if r["arm"] in ("caa", "probe", "probe_adj")]
        effect = {}
        for r in rows7:
            if r["x"] > 0:
                minus = next(q for q in rows7 if (q["arm"], q["layer"], q["where"], q["x"]) == (r["arm"], r["layer"], r["where"], -r["x"]))
                effect[(r["arm"], r["layer"], r["where"], r["x"])] = far_share(r["y"], keep_sel) - far_share(minus["y"], keep_sel)
        (name, layer, tokens, s), e = max(effect.items(), key=lambda kv: abs(kv[1]))
        meta["exp7"]["largest_fitted_effect"] = {"arm": name, "layer": layer, "where": tokens, "x": s, "far_share_plus_minus_minus": e}
        log(f"exp7: largest fitted effect on the selection half: {name} layer {layer} at {tokens} tokens, x {s}: "
            f"far share(+x) - far share(-x) = {e:+.3f}; 19 random directions there")
        d = dirs[f"horizon_last/L{layer:02d}/{name}"].shape[0]
        for k, v in enumerate(random_directions(d, 19, seed=20261127)):
            edit = LinearEdit(v, dmeta[f"horizon_last/L{layer:02d}"]["typical_norm"])
            for x in (s, -s):
                run_arm("7", f"random{k:02d}", layer, x, tokens, all_n,
                        lambda style, ns, x=x, edit=edit: {"edit": edit, "x": x, "layer": layer,
                                                           "positions": horizon_positions(tokens)(ns), "rows": None})
        log(f"exp7 done; {run.rate()}")

    # -- exp8 (PLAN2.md): fine strength sweep at the last horizon token
    if "exp8" in args.stages and dirs is not None:
        for layer in args.layers89:
            for name in ("caa", "caa_near_only", "probe", "probe_adj", "choice"):
                arm = linear("horizon_last", layer, name, horizon_positions("last"))
                for s in (0.0125, 0.025, 0.05, 0.075, 0.1, 0.15):
                    for x in (s, -s):
                        run_arm("8", name, layer, x, "last", all_n, arm(x))
            log(f"  exp8 fitted arms at layer {layer} done; {run.rate()}")
            d = dirs[f"horizon_last/L{layer:02d}/caa"].shape[0]
            for k, v in enumerate(random_directions(d, 19, seed=20261129)):
                edit = LinearEdit(v, dmeta[f"horizon_last/L{layer:02d}"]["typical_norm"])
                for s in (0.05, 0.1):
                    for x in (s, -s):
                        run_arm("8", f"random{k:02d}", layer, x, "last", all_n,
                                lambda style, ns, x=x, edit=edit: {"edit": edit, "x": x, "layer": layer,
                                                                   "positions": horizon_positions("last")(ns), "rows": None})
            log(f"  exp8 random arms at layer {layer} done; {run.rate()}")

    # -- exp9 (PLAN2.md): the curve by replacement at the last horizon token
    if "exp9" in args.stages:
        E9 = args.exp9_tag
        sfx = "" if E9 == "9" else f"_{E9}"
        absolute = args.exp9_absolute
        targets = [round(-0.2 + 0.1 * k, 1) for k in range(25)] if absolute else [round(-0.5 + 0.1 * k, 1) for k in range(11)]
        if args.exp9_drop_zero:
            targets = [t for t in targets if t != 0.0]
        lo_t, hi_t = targets[0], targets[-1]
        lay = list(args.layers89)
        rew = [[None] * N for _ in targets]            # rew[k][n] = {"text", "horizon", "l", "last"}
        with open(args.out / f"rewrites{sfx}.jsonl", "w") as f:
            for k, t in enumerate(targets):
                for n, it in enumerate(items):
                    h = f"{(1.0 if absolute else it['d_far']) * 10 ** t:.2f} {it['unit']}"
                    a, b = it["span"]
                    text = it["text"][:a] + h + it["text"][b:]
                    idx, decoded, _ = locate_span(lcm.tok, lcm.chat_text(text, False), text, a, a + len(h))
                    if decoded.strip() != h:
                        raise SystemExit(f"{it['uid']}: rewrite tokens decode to {decoded!r}, not {h!r}")
                    rew[k][n] = {"text": text, "horizon": h, "l": math.log10(float(h.split()[0]) / it["d_far"]), "last": idx[-1]}
                    f.write(json.dumps({"uid": it["uid"], "target": t, "horizon": h, "l": rew[k][n]["l"]}) + "\n")
        worst = max(abs(rew[k][n]["l"] - (t - math.log10(items[n]["d_far"]) if absolute else t)) for k, t in enumerate(targets) for n in all_n)
        log(f"exp9: {len(targets)} targets x {N} prompts rewritten; largest |l of the rewrite - target| {worst:.4f}")
        acts9 = torch.zeros(len(targets), N, len(lay), acts0[0].shape[-1])
        for k, t in enumerate(targets):
            ys = {}
            for style, ns in run.batches(items, all_n):
                y, a = run.forward([rew[k][n]["text"] for n in ns], style, [items[n]["far_label"] for n in ns],
                                   [items[n]["labels"] for n in ns], capture=[[rew[k][n]["last"]] for n in ns])
                for i, n in enumerate(ns):
                    ys[n] = y[i]
                    acts9[k, n] = a[i, lay, 0].float()
            if (E9, "text", None, t, "") not in done:
                write_row(readout_path, {"exp": E9, "arm": "text", "layer": None, "x": t, "where": "", "y": as_list(ys, N)})
                done.add((E9, "text", None, t, ""))
        log(f"exp9: rewrites read and captured; {run.rate()}")
        sel_idx = [n for n in all_n if sel[n]]
        tt = np.array(targets)
        last_idx = [[it["token_indices"][-1]] for it in items]
        # a prompt's own place on the target axis: l, or (absolute targets) log10 of its horizon in years
        own_l = np.clip(np.array([it["l"] + math.log10(it["d_far"]) if absolute else it["l"] for it in items]), lo_t, hi_t)
        d_log = np.array([math.log10(it["d_far"]) for it in items])
        EK = f"exp{E9}"
        meta[EK] = {"targets": targets, "layers": lay, "n_centroid_prompts": len(sel_idx), "max_rewrite_l_error": worst,
                    "absolute": absolute, "tag": E9}
        np.savez(args.out / f"centroids{sfx}.npz", targets=tt,
                 **{f"L{layer:02d}": acts9[:, sel_idx, li].mean(1).numpy() for li, layer in enumerate(lay)})

        def curve_at(Cn: np.ndarray, l: np.ndarray) -> np.ndarray:
            """Piecewise-linear curve through the rows of Cn (at `targets`), at each l (clamped): [len(l), d]."""
            l = np.clip(l, lo_t, hi_t)
            i = np.clip(np.searchsorted(tt, l, side="right") - 1, 0, len(targets) - 2)
            frac = ((l - tt[i]) / (tt[i + 1] - tt[i]))[:, None]
            return (1 - frac) * Cn[i] + frac * Cn[i + 1]

        def row_arm(edit, layer, vec_of):
            """vec_of(n) -> numpy [d]; the edit acts at each prompt's last horizon token."""
            def make(style, ns):
                rows = [{"token_indices": last_idx[n], "vec": torch.from_numpy(np.asarray(vec_of(n), dtype=np.float32)),
                         "donor": torch.from_numpy(np.asarray(vec_of(n), dtype=np.float32))[None]} for n in ns]
                return {"edit": edit, "x": 1.0, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]), "rows": rows}
            return make

        # gate: adding (rewrite's activation - own activation) must equal replacing by the rewrite's activation,
        # and a subspace replacement by the prompt's own activation must change nothing
        li0, layer0 = 0, lay[0]
        own_act = np.stack([acts0[n][layer0, len(items[n]["token_indices"]) - 1].float().numpy() for n in all_n])
        y_rep = run.readout(items, all_n, make_edit=row_arm(PatchEdit(), layer0, lambda n: acts9[0, n, li0].numpy()))
        y_add = run.readout(items, all_n, make_edit=row_arm(RowEdit("add"), layer0, lambda n: acts9[0, n, li0].numpy() - own_act[n]))
        Bq = torch.linalg.qr(torch.randn(acts9.shape[-1], 4, generator=torch.Generator().manual_seed(0))).Q.T.contiguous()
        y_sub = run.readout(items, all_n, make_edit=row_arm(RowEdit("subspace", Bq), layer0, lambda n: own_act[n]))
        g1 = max(abs(y_rep[n] - y_add[n]) for n in all_n)
        g2 = max(abs(y_sub[n] - y0[n]) for n in all_n)
        log(f"exp9 gate at layer {layer0}: max |replace - add of the difference| {g1:.4f}; max |own-subspace replace - unsteered| {g2:.4f}")
        meta[EK]["gate"] = {"replace_vs_add": g1, "own_subspace_vs_unsteered": g2}
        if g1 > 0.5 or g2 > 0.5:
            raise SystemExit("exp9 gate failed: the per-prompt edits do not act as specified")

        follow_sel = {}
        for li, layer in enumerate(lay):
            Cn = acts9[:, sel_idx, li].mean(1).double().numpy()                    # [11, d]
            own_c = curve_at(Cn, own_l)                                            # [N, d]
            beta = ((tt - tt.mean())[:, None] * (Cn - Cn.mean(0))).sum(0) / ((tt - tt.mean()) ** 2).sum()
            U, S, Vt = np.linalg.svd(Cn - Cn.mean(0), full_matrices=False)
            B = torch.from_numpy(Vt[:4].astype(np.float32))
            shifts = (0.1, -0.1, 0.2, -0.2, 0.3, -0.3)
            norms = {f"curve:{dl:+.1f}": float(np.linalg.norm(curve_at(Cn, own_l + dl) - own_c, axis=1).mean()) for dl in shifts}
            norms.update({f"line:{dl:+.1f}": float((np.abs(np.clip(own_l + dl, lo_t, hi_t) - own_l) * np.linalg.norm(beta)).mean()) for dl in shifts})
            meta[EK][f"L{layer}"] = {
                "pc_variance_share": (S ** 2 / (S ** 2).sum()).tolist(), "beta_norm_per_decade": float(np.linalg.norm(beta)),
                "centroid_norm": float(np.linalg.norm(Cn, axis=1).mean()),
                "adjacent_centroid_distance": np.linalg.norm(np.diff(Cn, axis=0), axis=1).tolist(), "mean_edit_norm": norms}
            log(f"  exp9 layer {layer}: centroid norm {meta[EK][f'L{layer}']['centroid_norm']:.1f}; variance on PCs "
                f"{[round(float(v), 3) for v in (S ** 2 / (S ** 2).sum())[:4]]}; |beta| per decade {np.linalg.norm(beta):.2f}; "
                f"adjacent centroid distances {[round(float(v), 2) for v in np.linalg.norm(np.diff(Cn, axis=0), axis=1)]}")
            for k, t in enumerate(targets):
                run_arm(E9, "own", layer, t, "last", all_n, row_arm(PatchEdit(), layer, lambda n, k=k: acts9[k, n, li].numpy()))
                run_arm(E9, "replace", layer, t, "last", all_n, row_arm(PatchEdit(), layer, lambda n, k=k: Cn[k]))
                run_arm(E9, "moveto", layer, t, "last", all_n, row_arm(RowEdit("add"), layer, lambda n, k=k: Cn[k] - own_c[n]))
                run_arm(E9, "sub4", layer, t, "last", all_n, row_arm(RowEdit("subspace", B), layer, lambda n, k=k: Cn[k]))
            if args.exp9_extra:                      # PLAN2.md round 4
                K_ = len(targets)
                fit_line = Cn.mean(0)[None] + (tt - tt.mean())[:, None] * beta[None]          # least-squares line through the centroids
                chord = Cn[0][None] + ((tt - lo_t) / (hi_t - lo_t))[:, None] * (Cn[-1] - Cn[0])[None]
                for k, t in enumerate(targets):
                    if 1 <= k <= K_ - 2:             # the centroid at t left out: the midpoint of its neighbours
                        run_arm(E9, "loo", layer, t, "last", all_n, row_arm(PatchEdit(), layer, lambda n, k=k: 0.5 * (Cn[k - 1] + Cn[k + 1])))
                    if 2 <= k <= K_ - 3:
                        run_arm(E9, "loo2", layer, t, "last", all_n, row_arm(PatchEdit(), layer, lambda n, k=k: 0.5 * (Cn[k - 2] + Cn[k + 2])))
                    run_arm(E9, "fitline", layer, t, "last", all_n, row_arm(PatchEdit(), layer, lambda n, k=k: fit_line[k]))
                    run_arm(E9, "chord", layer, t, "last", all_n, row_arm(PatchEdit(), layer, lambda n, k=k: chord[k]))
                    run_arm(E9, "lineto", layer, t, "last", all_n, row_arm(RowEdit("add"), layer, lambda n, t=t: (t - own_l[n]) * beta))
                    for kk in (1, 2, 8):
                        Bk = torch.from_numpy(Vt[:kk].astype(np.float32))
                        run_arm(E9, f"sub{kk}", layer, t, "last", all_n, row_arm(RowEdit("subspace", Bk), layer, lambda n, k=k: Cn[k]))
                pass
            if args.exp9_controls is not None and layer in args.exp9_controls:      # PLAN2.md round 5
                unit = beta / np.linalg.norm(beta)
                rng5 = np.random.default_rng(20261130)
                rand_units = rng5.standard_normal((9, Cn.shape[1]))
                rand_units /= np.linalg.norm(rand_units, axis=1, keepdims=True)
                perms = [rng5.permutation(len(targets)) for _ in range(9)]
                sizes = {}
                for k, t in enumerate(targets):
                    disp = Cn[k][None] - own_c                                   # [N, d]: the curve displacement
                    mag = np.linalg.norm(disp, axis=1) * np.sign(t - own_l)      # its length, signed by the direction of travel
                    sizes[t] = float(np.abs(mag).mean())
                    run_arm(E9, "lineto_m", layer, t, "last", all_n, row_arm(RowEdit("add"), layer, lambda n, mag=mag: mag[n] * unit))
                    for j in range(9):
                        run_arm(E9, f"randto{j}", layer, t, "last", all_n,
                                row_arm(RowEdit("add"), layer, lambda n, mag=mag, j=j: mag[n] * rand_units[j]))
                        Cp = Cn[perms[j]]
                        base_p = curve_at(Cp, own_l)
                        run_arm(E9, f"shufto{j}", layer, t, "last", all_n,
                                row_arm(RowEdit("add"), layer, lambda n, Cp=Cp, base_p=base_p, k=k: Cp[k] - base_p[n]))
                meta[EK][f"L{layer}"]["moveto_mean_norm_by_target"] = sizes
                meta[EK][f"L{layer}"]["lineto_mean_norm"] = float(np.mean([abs(t - own_l).mean() for t in targets]) * np.linalg.norm(beta))
                log(f"  exp9 controls at layer {layer} done: mean curve displacement norm {np.mean(list(sizes.values())):.1f}, "
                    f"mean least-squares line displacement norm {meta[EK][f'L{layer}']['lineto_mean_norm']:.1f}; {run.rate()}")
            if args.exp9_extra:
                meta[EK][f"L{layer}"]["line_residual_share"] = float(((Cn - fit_line) ** 2).sum() / ((Cn - Cn.mean(0)) ** 2).sum())
                meta[EK][f"L{layer}"]["loo_error_over_step"] = [float(np.linalg.norm(0.5 * (Cn[k - 1] + Cn[k + 1]) - Cn[k]) /
                                                                     (0.5 * np.linalg.norm(Cn[k + 1] - Cn[k - 1]))) for k in range(1, K_ - 1)]
                log(f"  exp9 extra arms at layer {layer} done; share of centroid variance off the fitted line "
                    f"{meta[EK][f'L{layer}']['line_residual_share']:.3f}; {run.rate()}")
            for dl in shifts:
                moved = curve_at(Cn, own_l + dl)
                run_arm(E9, "curve", layer, dl, "last", all_n, row_arm(RowEdit("add"), layer, lambda n, moved=moved: moved[n] - own_c[n]))
                step = np.clip(own_l + dl, lo_t, hi_t) - own_l
                run_arm(E9, "line", layer, dl, "last", all_n, row_arm(RowEdit("add"), layer, lambda n, step=step: step[n] * beta))
            rng = np.random.default_rng(20261129)
            for k in range(19):
                Cp = Cn[rng.permutation(len(targets))]
                base_p = curve_at(Cp, own_l)
                for dl in (0.2, -0.2):
                    moved = curve_at(Cp, own_l + dl)
                    run_arm(E9, f"shuffle{k:02d}", layer, dl, "last", all_n,
                            row_arm(RowEdit("add"), layer, lambda n, moved=moved, base_p=base_p: moved[n] - base_p[n]))
            rows9 = [r for r in rows_of(E9) if r["arm"] == "replace" and r["layer"] == layer]
            keep = [n for n in all_n if sel[n] and high[n]]
            eff = lambda r, n: r["x"] - d_log[n] if absolute else r["x"]          # the target as a multiple of the far delay
            follow_sel[layer] = float(np.mean([(r["y"][n] > 0) == (eff(r, n) > 0) for r in rows9 for n in keep if abs(eff(r, n)) >= 0.2]))
            log(f"  exp9 layer {layer} done: replace follows the target on {follow_sel[layer]:.3f} of the selection half; {run.rate()}")
        l9 = max(lay, key=lambda q: follow_sel[q])
        meta[EK]["replace_follow_selection_half"] = follow_sel
        meta[EK]["rule_layer"] = l9
        li = lay.index(l9)
        Cn = acts9[:, sel_idx, li].mean(1).double().numpy()
        own_c = curve_at(Cn, own_l)
        beta = ((tt - tt.mean())[:, None] * (Cn - Cn.mean(0))).sum(0) / ((tt - tt.mean()) ** 2).sum()
        if args.exp9_extra:                          # generation check of the centroid replacement at the rule layer
            for t in [q for q in (0.4, 0.8, 1.2, 1.6, 2.0) if q in targets] or targets[1::3]:
                gk = (f"{E9}:replace:{t:+.1f}", l9)
                if gk in gens:
                    continue
                k = targets.index(t)
                g = run.generate(items, all_n, args.max_new, args.gen_batch, make_edit=row_arm(PatchEdit(), l9, lambda n, k=k: Cn[k]))
                gens[gk] = {"arm": gk[0], "layer": l9, "replies": as_list(g, N)}
                write_row(base_path, gens[gk])
                row = next(r for r in rows_of(E9) if r["arm"] == "replace" and r["layer"] == l9 and r["x"] == t)
                both = [n for n in all_n if g[n]["choice"]]
                log(f"exp9 generation replace {t:+.1f} at layer {l9}: parsed {len(both)} of {N}; generated choice equals the readout's "
                    f"sign on {sum((row['y'][n] > 0) == (g[n]['choice'] == 'far') for n in both)} of {len(both)}")
        for kind in ("curve", "line") if E9 == "9" else ():
            for dl in (0.2, -0.2):
                if (f"9:{kind}:{dl:+.1f}", l9) in gens:
                    continue
                if kind == "curve":
                    moved = curve_at(Cn, own_l + dl)
                    make = row_arm(RowEdit("add"), l9, lambda n, moved=moved: moved[n] - own_c[n])
                else:
                    step = np.clip(own_l + dl, lo_t, hi_t) - own_l
                    make = row_arm(RowEdit("add"), l9, lambda n, step=step: step[n] * beta)
                g = run.generate(items, all_n, args.max_new, args.gen_batch, make_edit=make)
                gens[(f"9:{kind}:{dl:+.1f}", l9)] = {"arm": f"9:{kind}:{dl:+.1f}", "layer": l9, "replies": as_list(g, N)}
                write_row(base_path, gens[(f"9:{kind}:{dl:+.1f}", l9)])
                row = next(r for r in rows_of("9") if r["arm"] == kind and r["layer"] == l9 and r["x"] == dl)
                both = [n for n in all_n if g[n]["choice"]]
                same = sum((row["y"][n] > 0) == (g[n]["choice"] == "far") for n in both)
                log(f"exp9 generation {kind} {dl:+.1f} at layer {l9}: parsed {len(both)} of {N}; generated choice equals the "
                    f"readout's sign on {same} of {len(both)}")
        log(f"exp9 done; {run.rate()}")

    # -- exp12 (PLAN2.md, round 3): interpolation along the chord between two horizons' activations
    if "exp12" in args.stages:
        pairs12 = [(-0.1, 0.5), (-0.5, 0.1), (-0.3, 0.3)]
        xs = [round(0.1 * k, 1) for k in range(1, 11)]
        lay = [q for q in args.layers12 if q < L]
        meta["exp12"] = {"pairs": pairs12, "layers": lay, "x": xs, "curvature": {}}

        def rewrite(it, l_t):
            """The prompt with its horizon at l_t, the number written in 5 tokens: (text, token indices) or None."""
            h = donor_horizon(it["d_far"] * 10 ** l_t, 5, it["unit"])
            if h is None:
                return None
            a, b = it["span"]
            text = it["text"][:a] + h + it["text"][b:]
            idx, decoded, _ = locate_span(lcm.tok, lcm.chat_text(text, False), text, a, a + len(h))
            return (text, idx) if decoded.strip() == h else None

        def read(texts_idx: dict, capture_it: bool):
            """texts_idx {n: (text, idx)} -> y {n}, acts {n: [len(lay), n_tok, d]} (if capture_it)."""
            ys, acts = {}, {}
            for style, ns in run.batches(items, sorted(texts_idx)):
                y, a = run.forward([texts_idx[n][0] for n in ns], style, [items[n]["far_label"] for n in ns],
                                   [items[n]["labels"] for n in ns], capture=[texts_idx[n][1] for n in ns] if capture_it else None)
                for i, n in enumerate(ns):
                    ys[n] = y[i]
                    if capture_it:
                        acts[n] = a[i][lay, :len(texts_idx[n][1])].clone()
            return ys, acts

        for la, lb in pairs12:
            name = f"{la:+.1f}>{lb:+.1f}"
            A, B, M = ({n: r for n in all_n if (r := rewrite(items[n], q)) is not None} for q in (la, lb, (la + lb) / 2))
            ok = [n for n in all_n if n in A and n in B and A[n][1] == B[n][1]]
            yA, aA = read({n: A[n] for n in ok}, True)
            yB, aB = read({n: B[n] for n in ok}, True)
            okm = [n for n in ok if n in M and M[n][1] == A[n][1]]
            _, aM = read({n: M[n] for n in okm}, True)
            # how far the real midpoint's activation is from the chord's midpoint, in units of the chord's length
            curv = {}
            for li, layer in enumerate(lay):
                num = torch.stack([(0.5 * (aA[n][li].float() + aB[n][li].float()) - aM[n][li].float()).norm(dim=-1) for n in okm])   # [n, tok]
                den = torch.stack([(aB[n][li].float() - aA[n][li].float()).norm(dim=-1) for n in okm])
                ratio = num / den.clamp_min(1e-6)
                curv[layer] = {"last_token": float(ratio[:, -1].mean()), "number_tokens": float(ratio[:, :-1].mean()),
                               "chord_norm_last": float(den[:, -1].mean()), "chord_norm_number": float(den[:, :-1].mean())}
            meta["exp12"]["curvature"][name] = curv
            log(f"exp12 {name}: {len(ok)} prompts with both ends in the same tokens ({len(okm)} with the midpoint too); "
                f"midpoint off the chord (share of chord length), last token: " + " ".join(f"L{q}:{curv[q]['last_token']:.2f}" for q in lay))
            for x, ys in ((0.0, yA), (1.0, yB)):
                if ("12", f"text:{name}", None, x, "") not in done:
                    write_row(readout_path, {"exp": "12", "arm": f"text:{name}", "layer": None, "x": x, "where": "", "y": as_list(ys, N)})
            for x in xs[:-1]:
                if ("12", f"text:{name}", None, x, "") in done:
                    continue
                T = {n: r for n in ok if (r := rewrite(items[n], la + x * (lb - la))) is not None}
                ys, _ = read(T, False)
                write_row(readout_path, {"exp": "12", "arm": f"text:{name}", "layer": None, "x": x, "where": "", "y": as_list(ys, N)})
            for li, layer in enumerate(lay):
                for x in xs:
                    key = ("12", f"chord:{name}", layer, x, "all")
                    if key in done:
                        continue
                    def make(style, ns, li=li, layer=layer, x=x):
                        rows = [{"token_indices": A[n][1], "donor": aB[n][li]} for n in ns]
                        return {"edit": PatchEdit(), "x": x, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]), "rows": rows}
                    y = run.readout(items, ok, text_of=lambda it, A=A: A[items.index(it)][0], make_edit=make)
                    write_row(readout_path, {"exp": "12", "arm": f"chord:{name}", "layer": layer, "x": x, "where": "all", "y": as_list(y, N)})
                    done.add(key)
            log(f"exp12 {name} done; {run.rate()}")

    meta["finished_utc"] = utc_now()
    meta["n_prompt_passes"] = run.n_passes
    (args.out / args.meta_out).write_text(json.dumps(meta, indent=1) + "\n")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
