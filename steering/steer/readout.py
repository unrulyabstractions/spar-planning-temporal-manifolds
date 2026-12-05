"""The thinking-off readout, with or without an edit, and generation under the same edits.

With thinking off the model's reply opens with the same few tokens every time ("I choose:"), then the option's label.
The readout of a prompt is

    y = logit(far option's label) - logit(near option's label)

at the position after that opening: one forward pass over model input + opening, no generation. y > 0 reads as
"chooses far". The opening and the two label tokens are not assumed: `read_openings` takes them from unsteered
replies, per label style ("a)/b)", "1)/2)", ...), and refuses if the replies do not agree on one opening.

`Runner` holds the model and those tokens. Its passes take an optional edit as the keyword arguments of
steer.hooks.steering (edit, x, layer, positions, rows); a pass can also return the activations at chosen tokens at
every layer. Prompts in one batch are left-padded; items come from steer/items.py.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from pbank.answers import parse_choice
from pbank.local_model import LocalChatModel, log
from steer.edits import ROLE_GENERATED, EditContext
from steer.hooks import steering
from steer.layers import capture, capture_all, n_layers
from steer.sites import locate_label


def from_prompt_end(ctx: EditContext) -> torch.Tensor:
    """positions: the last prompt token and every token after it (the reply's opening), in a readout pass."""
    gen = ctx.role == ROLE_GENERATED
    return ctx.position >= int(ctx.position[gen].min()) - 1


def style_of(item: dict) -> str:
    return "/".join(item["labels"])


def near_label(item: dict) -> str:
    return next(q for q in item["labels"] if q != item["far_label"])


def read_openings(tok, items: list[dict], replies: list[dict], min_share: float = 0.9):
    """The reply's tokens before the label, and each label's token, per label style, from unsteered replies
    (Runner.generate's rows, in item order).

    Returns (openings {style: [token ids]}, label_ids {style: {label: token id}}). The opening is the commonest one
    among the replies that parse; ValueError if it is written in less than min_share of them, or if a label's token
    is unknown. A label no reply chose gets the other label's token with the label's first character swapped, if
    that is a single token."""
    seen, label_tok = {}, {}
    for it, r in zip(items, replies):
        site = locate_label(tok, r["generated_ids"], tuple(it["labels"]), False) if r["choice"] else None
        if site is None:
            continue
        style = style_of(it)
        seen.setdefault(style, Counter())[tuple(r["generated_ids"][:site.label_index])] += 1
        chosen = it["far_label"] if r["choice"] == "far" else near_label(it)
        label_tok.setdefault(style, {}).setdefault(chosen, Counter())[r["generated_ids"][site.label_index]] += 1
    openings, label_ids = {}, {}
    for style, c in seen.items():
        ids, n = c.most_common(1)[0]
        openings[style] = list(ids)
        label_ids[style] = {lab: cc.most_common(1)[0][0] for lab, cc in label_tok[style].items()}
        for lab in style.split("/"):
            if lab not in label_ids[style]:
                seen_lab, seen_id = next(iter(label_ids[style].items()))
                swapped = tok(tok.decode([seen_id]).replace(seen_lab[0], lab[0]), add_special_tokens=False)["input_ids"]
                if len(swapped) == 1:
                    label_ids[style][lab] = swapped[0]
                    log(f"  {style}: no reply chose {lab}; its token is derived by swapping the character")
        log(f"opening for {style}: {[tok.decode([i]) for i in ids]} in {n} of {sum(c.values())} parsed replies; "
            f"label tokens { {lab: tok.decode([i]) for lab, i in label_ids[style].items()} } "
            f"(counts { {lab: dict(cc) for lab, cc in label_tok[style].items()} })")
        if n < min_share * sum(c.values()) or len(label_ids[style]) != 2:
            raise ValueError(f"{style}: no single opening in enough replies, or a label never chosen; cannot read out")
    return openings, label_ids


class Runner:
    def __init__(self, lcm: LocalChatModel, batch: int):
        self.lcm, self.model, self.tok, self.batch = lcm, lcm.model, lcm.tok, batch
        self.openings: dict[str, list[int]] = {}
        self.label_ids: dict[str, dict[str, int]] = {}
        self.n_passes = 0
        self.t0 = time.time()

    def chat_text(self, text: str) -> str:
        """The model input for a prompt text, thinking off."""
        return self.lcm.chat_text(text, False)

    def chat_ids(self, text: str) -> list[int]:
        return self.tok(self.chat_text(text), add_special_tokens=False)["input_ids"]

    def batches(self, items: list[dict], which: list[int], batch: Optional[int] = None):
        """Indices grouped by label style (the opening differs), then cut into batches (of self.batch, or `batch`)."""
        batch = batch or self.batch
        by_style: dict[str, list[int]] = {}
        for n in which:
            by_style.setdefault(style_of(items[n]), []).append(n)
        for style, ns in by_style.items():
            for k in range(0, len(ns), batch):
                yield style, ns[k:k + batch]

    @torch.no_grad()
    def forward(self, texts: list[str], style: str, far_labels: list[str], labels: list[list[str]],
                edit=None, x=1.0, layer=None, positions=None, rows=None, capture: Optional[list[list[int]]] = None):
        """One padded pass over model input + opening. Returns y [batch] (floats) and, if `capture` (token indices
        per row, counted without padding) is given, the activations there at every layer:
        [batch, n_layers + 1, max tokens, d] in the model's dtype (rows with fewer tokens are zero-padded at the
        end). A capturing pass is not edited."""
        if capture is not None and edit is not None:
            raise ValueError("a pass either captures or is edited, not both")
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
        ids_ = self.label_ids[style]
        y = [float(logits[i, ids_[far]] - logits[i, ids_[next(q for q in labs if q != far)]])
             for i, (far, labs) in enumerate(zip(far_labels, labels))]
        return y, acts_out

    @torch.no_grad()
    def logprobs_from(self, texts: list[str], style: str, starts: list[int], edit=None, x=1.0, layer=None,
                      positions=None, rows=None) -> tuple[list[torch.Tensor], list[list[int]]]:
        """One padded pass over model input + opening, as `forward` runs it, keeping the next-token
        log-probabilities from token starts[i] (counted without padding) to the end: per row [tokens, vocabulary],
        float32 on the model's output device, the last row being the answer slot. Also the token ids after
        starts[i], per row. For the damage measures (steer/damage.py). The whole sequence's logits are held at
        once, so use small batches."""
        opening = self.openings[style]
        seqs = [self.chat_ids(t) + opening for t in texts]
        T = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (T - len(s)) + s for s in seqs], device=self.lcm.input_device)
        am = torch.tensor([[0] * (T - len(s)) + [1] * len(s) for s in seqs], device=self.lcm.input_device)
        if edit is None:
            logits = self.model(input_ids=ids, attention_mask=am, use_cache=False).logits
        else:
            with steering(self.model, edit, x, layer, positions, rows=rows, prompt_len=T - len(opening)):
                logits = self.model(input_ids=ids, attention_mask=am, use_cache=False).logits
        self.n_passes += len(texts)
        out = [torch.log_softmax(logits[i, T - len(s) + st:].float(), -1) for i, (s, st) in enumerate(zip(seqs, starts))]
        return out, [s[st + 1:] for s, st in zip(seqs, starts)]

    @torch.no_grad()
    def activations(self, texts: list[str], token_indices: list[list[int]], layers: list[int]) -> torch.Tensor:
        """The activations of prompt texts at the given tokens (per row, counted without padding) and layers:
        [batch, len(layers), max tokens, d], float32 on the CPU. One padded pass over the model input alone, with no
        opening and no readout, so it needs no label tokens: for prompts that are not items. The model is causal,
        so these are the activations a readout pass has at the same tokens."""
        seqs = [self.chat_ids(t) for t in texts]
        T = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (T - len(s)) + s for s in seqs], device=self.lcm.input_device)
        am = torch.tensor([[0] * (T - len(s)) + [1] * len(s) for s in seqs], device=self.lcm.input_device)
        with capture(self.model, layers) as acts:
            try:
                self.model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1)
            except TypeError:
                self.model(input_ids=ids, attention_mask=am, use_cache=False)
        out = torch.zeros(len(texts), len(layers), max(map(len, token_indices)), acts[layers[0]].shape[-1])
        for i, idx in enumerate(token_indices):
            pos = [T - len(seqs[i]) + k for k in idx]
            for j, layer in enumerate(layers):
                out[i, j, :len(idx)] = acts[layer][i, pos].float().to("cpu")
        self.n_passes += len(texts)
        return out

    def readout(self, items: list[dict], which: list[int], text_of: Optional[Callable[[int], str]] = None,
                make_edit=None, capture_of: Optional[Callable[[int], list[int]]] = None):
        """y per item index in `which`: {n: y}. text_of(n): the text to run for item n (default its own).
        make_edit(ns) -> the edit's keyword arguments for the batch of items ns (edit, x, layer, positions, rows).
        capture_of(n): token indices to capture for item n; then returns (y, acts) with acts {n: [n_layers + 1,
        tokens, d]} (Runner.forward)."""
        text_of = text_of or (lambda n: items[n]["text"])
        out, acts = {}, {}
        for style, ns in self.batches(items, which):
            kw = make_edit(ns) if make_edit else {}
            if capture_of:
                kw["capture"] = [capture_of(n) for n in ns]
            y, a = self.forward([text_of(n) for n in ns], style, [items[n]["far_label"] for n in ns],
                                [items[n]["labels"] for n in ns], **kw)
            out.update(zip(ns, y))
            if capture_of:
                acts.update((n, a[k]) for k, n in enumerate(ns))
        return (out, acts) if capture_of else out

    def generate(self, items: list[dict], which: list[int], max_new: int, gen_batch: int, make_edit=None,
                 text_of: Optional[Callable[[int], str]] = None) -> dict[int, dict]:
        """Greedy replies, thinking off, per item index: {"answer", "choice" ("far", "near" or None), "status",
        "n_generated", "generated_ids"}. make_edit and text_of as in readout."""
        text_of = text_of or (lambda n: items[n]["text"])
        out = {}
        for k in range(0, len(which), gen_batch):
            ns = which[k:k + gen_batch]
            texts = [text_of(n) for n in ns]
            kw = make_edit(ns) if make_edit else None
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
    """Append one JSON row and flush (a stopped run keeps what it wrote)."""
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def as_list(d: dict, n: int) -> list:
    """{item index: value} as a list over all n items, None where absent."""
    return [d.get(k) for k in range(n)]


def far_share(y: list, keep: list[bool]) -> float:
    """Share of the kept items whose readout is positive (reads as far)."""
    v = [q > 0 for q, k in zip(y, keep) if k and q is not None]
    return float(np.mean(v)) if v else float("nan")
