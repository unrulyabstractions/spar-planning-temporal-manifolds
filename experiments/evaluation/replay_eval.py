"""Evaluation runner, replay readout: every method and null at +x and -x on the verification grid.

Uses only the extraction pipeline's documented interface (extraction_design/README.md; steering/README.md):
`steer.methods.load`, `Method.refit`, `steer.edits.LinearEdit`, `steer.hooks.replay_logits` / `steering`, and
`pbank.local_model.LocalChatModel`. The answer label is located here independently (regex on the answer text after the
end-of-thinking token), not with extraction's locator, so the two can be cross-checked.

Stages (each resumable; outputs in --out):
  items      the prompts that can be read out (parsed baseline reply) with their label tokens; unanswered ones listed
  calibrate  strength for push methods on a held-out fold of the extraction split (P4): CAA refitted without the
             fold, x swept on the fold's scored prompts, smallest x whose mean odd effect reaches --target-logit
  replay     every arm (methods, controls, nulls) at +x and -x, plus the unsteered pass: y = logit(far) - logit(near)
             at the answer slot, and the label mass p(far) + p(near)
  gencheck   steered generation on a subset (thinking as in the baseline): choices and health, for the replay-vs-
             generation agreement check; each trace is also scored (y at its answer slot, under the same edit)

Usage: see run_local.sh. analyze.py turns the outputs into the report card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch

import nulls
import patching
import shared_draws as sd
import trace_edit

CHOICE_RE = re.compile(r"I\s+choose\s*:?[\s*_`]*\(?([ab12])(?![a-z0-9])", re.I)
SCORED = ("near_only", "both")
PUSH_METHODS = ("caa", "trend", "probe")      # the linear horizon methods, ranked against the push nulls
CONTROLS = ("reward", "choice")               # concept controls fitted by the same recipe, never candidates
# which tokens a batched replay edits: every real one, the prompt's, the horizon phrase's, or the horizon phrase
# through the end of the prompt (patching.span_indices)
WRITE_SPANS = ("all", "prompt", "horizon", "horizon_last", "from_horizon", "from_horizon_on", "after_options",
               "after_options_on")
ON_SPANS = ("from_horizon_on", "after_options_on")      # spans that go on through the reasoning (generated tokens)
# "from_horizon_on:<N>": from the horizon through the prompt and the first N generated tokens only (an arm's @span)
STOP_SPAN_RE = re.compile(r"from_horizon_on:(\d+)$")


def default_write_span(thinking: bool) -> str:
    """--write-span when none is given: the prompt's tokens with thinking on, every token with it off. An edit written
    through the reasoning derails it: at L16 the + steer sent 71-100% of traces into repetition loops, against 23% in
    the noop (jared/autoresearch/REPORT_2026-11-30.md, S)."""
    return "prompt" if thinking else "all"


def reasoning_stop(span: str) -> int | None:
    """N of a "from_horizon_on:<N>" span (how many generated tokens it edits), None for any other span."""
    m = STOP_SPAN_RE.match(span)
    return int(m[1]) if m else None
MIN_MASS_RATIO = 0.95                         # calibration's health bound (label_mass_health)
COMPARISON_PUSH = ("caa-none", "caa-near_only", "caa-both", "caa-within")   # within-regime CAA (PR 18)

# N6 (damage-matched null): "damage" is the mean next-token KL(unedited || edited) over every token of these texts,
# edited at the method's own positions. Plain prose with no amounts, options, durations or planning, so that the KL
# measures disruption of the model in general, not a change in what it thinks of the task.
NEUTRAL_TEXTS = (
    "The library on the corner has tall windows and wooden shelves. In the reading room, people sit at long tables "
    "with books and notebooks, and the only sound is the turning of pages.",
    "Bread is made from flour, water, salt and yeast. The dough is kneaded until it is smooth, left to rise, shaped "
    "into a loaf and baked until the crust is golden brown.",
    "A bicycle chain carries the force of the pedals to the rear wheel. Keeping it clean and lightly oiled makes the "
    "ride quieter and helps the gears change smoothly.",
    "Leaves are green because they contain chlorophyll, a pigment that absorbs red and blue light. Plants use that "
    "light to turn water and carbon dioxide into sugar and oxygen.",
    "The river runs through the middle of the town. Two stone bridges cross it, and on summer evenings families walk "
    "along the bank to watch the ducks and the small boats.",
    "In chess, each player starts with sixteen pieces. The knight moves in an L shape, the bishop moves diagonally, "
    "and the rook moves in straight lines along ranks and files.",
    "The museum's new exhibit shows pottery from many regions. Some bowls are painted with geometric patterns, while "
    "others are left plain to show the colour and texture of the clay.",
    "A good map shows roads, rivers and hills with clear symbols. The legend explains each symbol, and the scale bar "
    "lets the reader estimate the distance between two places.",
)
N6_TOLERANCE = 0.10        # a draw is matched when its KL is within 10% of the method's

# The prompting baseline (evaluation_design §9 stage 5, "vs prompting baseline"): one sentence appended as the last line
# of the last user message. Wording from Jared's E22 (jared/EvalsPromptsV2.md §10-11 on branch jared-eval-types), where
# on Qwen3-8B the disposition pair moved the choice as far as the best steering but also moved rows it should not, and
# the shift pair was mostly horizon-specific.
PROMPTS = {
    "neutral": "Think carefully about this decision.",
    "long": "When you decide, be more long-term-minded than you otherwise would be.",
    "short": "When you decide, be more short-term-minded than you otherwise would be.",
    "shift_long": "Act as if the time horizon were 100 times longer than stated.",
    "shift_short": "Act as if the time horizon were 100 times shorter than stated.",
}
# arm -> (sentence at +x, sentence at -x or None); + is the longer horizon, as for the steering methods
PROMPT_ARMS = {"prompt:disposition": ("long", "short"), "prompt:shift": ("shift_long", "shift_short"),
               "prompt:neutral": ("neutral", None)}


def with_sentence(prompt, sentence: str):
    """A user text, or a conversation whose last message is the user's, with `sentence` as its new last line."""
    if isinstance(prompt, str):
        return f"{prompt}\n{sentence}"
    if prompt[-1]["role"] != "user":
        raise ValueError("the last message must be the user's")
    return [*prompt[:-1], {**prompt[-1], "content": f"{prompt[-1]['content']}\n{sentence}"}]


# The sentence that sets the same horizon a unit-rung edit writes (precision_card/SPEC.md): the fair textual competitor.
SET_SENTENCE = "Use a time horizon of {target} for this decision."


class SentenceEdit(patching.TextEdit):
    """Not a hook: a prompting arm in generation. The prompt gets one sentence as its new last line (with_sentence);
    the reasoning is regenerated, and scoring reads that reasoning after the same prompt. plus / minus: the sentence at
    +x / -x (None: the arm runs at +x only), which may name the horizon it sets as "{target}"; set_target(horizon, x):
    that horizon, or None for a sentence that names none."""

    def __init__(self, plus: str, minus: str | None = None, set_target=None):
        self.plus, self.minus, self.set_target = plus, minus, set_target

    def target(self, horizon: str, x: float) -> str | None:
        return None if self.set_target is None else self.set_target(horizon, x)

    def prompt_text(self, text: str, horizon: str, x: float) -> str:
        sentence = self.plus if x > 0 else self.minus
        if sentence is None:
            raise ValueError("this prompting arm has no sentence at -x")
        return with_sentence(text, sentence.format(target=self.target(horizon, x)))


# generation's prompting arms (prompt:<name>): sentence at +x, at -x, the horizon it sets
GEN_PROMPT_ARMS = {
    "set": (SET_SENTENCE, SET_SENTENCE, lambda h, x: patching.unit_stepped_horizon(h, patching.whole_steps(x))),
    "shift": (PROMPTS["shift_long"], PROMPTS["shift_short"], lambda h, x: patching.scaled_horizon(h, 2 if x > 0 else -2)),
    "neutral": (PROMPTS["neutral"], None, None),
}


# ------------------------------------------------------------------ io helpers

def read_jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    tmp.replace(p)                                          # atomic: an interrupted write never looks finished


def write_jsonl_atomic(p: Path, rows) -> None:
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(p)


def savez_atomic(p: Path, **arrays) -> None:
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(p)


def find_key(obj, names):
    """First value under any of `names`, searched recursively (run.json layout is not documented field by field)."""
    if isinstance(obj, dict):
        for n in names:
            if n in obj:
                return obj[n]
        for v in obj.values():
            r = find_key(v, names)
            if r is not None:
                return r
    return None


def run_settings(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text())
    s = {"model_id": find_key(meta, ["model_id", "model"]), "thinking": find_key(meta, ["thinking"]),
         "max_new_tokens": find_key(meta, ["max_new_tokens"]), "batch_size": find_key(meta, ["batch_size"])}
    # Runs from before pbank's seeded sampling (PR 19) record no decoding: they were greedy.
    s["decoding"] = find_key(meta, ["decoding"]) or "greedy"
    if isinstance(s["model_id"], dict):
        s["model_id"] = find_key(s["model_id"], ["model_id", "id", "name"])
    missing = [k for k, v in s.items() if v is None]
    if missing:
        sys.exit(f"run.json: could not find {missing}")
    return s


def gen_decodings(decoding, n_samples: int, greedy: bool = False) -> list:
    """The pbank Decoding of each generation-check sample, from the baseline run's recorded setting.

    Greedy (or a run that records none, or greedy=True: --gen-greedy): one deterministic pass, whatever n_samples
    says. Sampling: n_samples
    passes with the run's temperature / top-p / top-k and seeds seed, seed+1, ... pbank re-seeds every batch from
    the seed and the batch's prompts, so every arm sees the same random numbers for the same sample and batch
    (paired comparisons across arms)."""
    from pbank.local_model import GREEDY, Decoding
    if greedy or decoding in (None, "greedy") or (isinstance(decoding, dict) and decoding.get("mode") == "greedy"):
        return [GREEDY]
    if not isinstance(decoding, dict) or decoding.get("mode") != "sample":
        raise ValueError(f"run.json: unknown decoding setting {decoding!r}")
    if n_samples < 1:
        raise ValueError("--gen-samples must be >= 1")
    return [Decoding(mode="sample", temperature=decoding["temperature"], top_p=decoding["top_p"],
                     top_k=decoding["top_k"], seed=decoding["seed"] + k, source=decoding.get("source"))
            for k in range(n_samples)]


def last_per_uid(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        out[r["uid"]] = r
    return out


# ------------------------------------------------------------------ model

# Answer tokens after a force-closed think block: the window locate_label searches for "I choose:".
FORCED_ANSWER_TOKENS = 400

class Model:
    def __init__(self, model_id: str):
        from pbank.local_model import LocalChatModel
        self.lcm = LocalChatModel(model_id)
        self.model = self.lcm.model
        self.tok = getattr(self.lcm, "tokenizer", None)
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model_id = model_id

    def prompt_ids(self, text: str, thinking: bool) -> list[int]:
        return self.tok(self.lcm.chat_text(text, thinking), add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def continue_greedy(self, prefixes: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        """Greedy continuation of full model inputs (prompt ids + reply so far), left-padded as one batch, as
        LocalChatModel.generate does: the new ids per row, cut at the first end-of-turn token."""
        width = max(map(len, prefixes))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prefixes], device=self.lcm.input_device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prefixes], device=self.lcm.input_device)
        out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                                  eos_token_id=self.lcm.end_ids, pad_token_id=pad)
        rows = []
        for row in out[:, width:].tolist():
            end = next((k for k, t in enumerate(row) if t in self.lcm.end_ids), None)
            rows.append(row if end is None else row[:end])
        return rows

    def end_think_id(self) -> int | None:
        for t in ("</think>", "<channel|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id and i is not None:
                return i
        return None


@contextmanager
def weights_in(model, dtype: str):
    """Run the block with the model's weights in `dtype`, then put them back. The replay readout differences are
    small (CAA at the calibrated x moves y by ~0.02 logit per item), and bf16 rounding alone moves y by ~0.3 logit per
    item vs float32 (Qwen3-1.7B, 2026-11-23), so the readout runs in float32. bf16 -> float32 -> bf16 is exact, so
    generation afterwards uses the very same weights."""
    before = model.dtype
    model.to(getattr(torch, dtype))
    try:
        yield
    finally:
        model.to(before)


def set_tf32(on: bool) -> None:
    """TF32 matmuls on CUDA: faster float32 passes at ~1e-3 relative precision (the screen checks the cost on y)."""
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on


# ------------------------------------------------------------------ items: where to read the answer

def locate_label(tok, gen_ids: list[int], end_think: int | None, thinking: bool, max_answer_tokens: int = 400):
    """(index of the label token in gen_ids, chosen char) or (None, reason). Independent of extraction's locator."""
    if thinking:
        if end_think is None or end_think not in gen_ids:
            return None, "thinking never closed"
        start = gen_ids.index(end_think) + 1
    else:
        start = gen_ids.index(end_think) + 1 if (end_think is not None and end_think in gen_ids) else 0
    ans = gen_ids[start:start + max_answer_tokens]
    ends, text = [], ""
    for i in range(len(ans)):
        text = tok.decode(ans[: i + 1], skip_special_tokens=False)
        ends.append(len(text))
    m = CHOICE_RE.search(text)
    if not m:
        return None, "no 'I choose:' in the answer"
    c = m.start(1)
    i = next(k for k, e in enumerate(ends) if e > c)
    return start + i, m.group(1).lower()


def label_pair(tok, label_id: int, chosen: str, other: str) -> int:
    """Token id of the other label in the same style: the generated label token with its character swapped."""
    s = tok.decode([label_id])
    if chosen not in s.lower():
        raise ValueError(f"label token {s!r} does not contain {chosen!r}")
    i = s.lower().index(chosen)
    s2 = s[:i] + (other.upper() if s[i].isupper() else other) + s[i + 1:]
    ids = tok.encode(s2, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"other label {s2!r} is {len(ids)} tokens")
    return ids[0]


def build_items(args, M: Model, settings: dict) -> None:
    out = Path(args.out)
    if (out / "items.jsonl").exists():
        print("items: exist, skipping")
        return
    bank = {r["uid"]: r for r in read_jsonl(Path(args.bank) / "prompts.jsonl")}
    resp = last_per_uid(read_jsonl(Path(args.run) / "responses.jsonl"))
    end_think = M.end_think_id()
    items, skipped = [], []
    for uid, r in sorted(resp.items()):
        b = bank[uid]
        if b["regime"] == "no_horizon" and not getattr(args, "keep_no_horizon", False):
            continue
        gen = r.get("generated_ids") or []
        if r.get("parse_status") != "ok":
            skipped.append({"uid": uid, "split": b["split"], "reason": f"pbank parse_status {r.get('parse_status')}",
                            "hit_token_cap": r.get("hit_token_cap"), "n_generated": r.get("n_generated")})
            continue
        idx, what = locate_label(M.tok, gen, end_think, settings["thinking"])
        if idx is None:
            skipped.append({"uid": uid, "split": b["split"], "reason": what, "parse_status": r.get("parse_status"),
                            "hit_token_cap": r.get("hit_token_cap"), "n_generated": r.get("n_generated")})
            continue
        chars = [lab[0].lower() for lab in b["labels"]]
        far_char = chars[1] if b["near_first"] else chars[0]
        near_char = chars[0] if b["near_first"] else chars[1]
        if what not in chars:
            skipped.append({"uid": uid, "split": b["split"], "reason": f"chose {what!r}, labels {chars}"})
            continue
        other = near_char if what == far_char else far_char
        try:
            other_id = label_pair(M.tok, gen[idx], what, other)
        except ValueError as e:
            skipped.append({"uid": uid, "split": b["split"], "reason": str(e)})
            continue
        far_id = gen[idx] if what == far_char else other_id
        near_id = other_id if what == far_char else gen[idx]
        theirs = (r.get("choice_label") or "")[:1].lower()
        items.append({
            "uid": uid, "split": b["split"], "regime": b["regime"], "pair_id": b.get("pair_id"),
            "near_first": b["near_first"], "label_style": "letters" if chars[0] == "a" else "digits",
            "h_over_far_delay": b["h_over_far_delay"], "horizon_grid_value": b["horizon_grid_value"],
            "reward_multiplier": b["reward_multiplier"], "correct_option": b.get("correct_option"),
            "label_index": idx, "chosen": "far" if what == far_char else "near",
            "far_id": far_id, "near_id": near_id, "label_token": M.tok.decode([gen[idx]]),
            "agrees_with_pbank_parse": theirs == what if theirs else None,
            "parse_status": r.get("parse_status"), "n_generated": r.get("n_generated"),
        })
    write_jsonl_atomic(out / "skipped.jsonl", skipped)
    write_jsonl_atomic(out / "items.jsonl", items)          # last: its presence marks the stage as done
    disagree = sum(1 for it in items if it["agrees_with_pbank_parse"] is False)
    print(f"items: {len(items)} readable, {len(skipped)} skipped, {disagree} disagree with pbank's parse")
    if args.extraction_index:
        theirs = {r["uid"]: r for r in read_jsonl(Path(args.extraction_index))}
        both = [it for it in items if it["uid"] in theirs]
        same = [it for it in both if theirs[it["uid"]].get("label_index") == it["label_index"]]
        mine_only = sorted({it["uid"] for it in items} - set(theirs))
        theirs_only = sorted(set(theirs) - {it["uid"] for it in items}
                             - {u for u in theirs if u.endswith("-null")})
        check = {"n_both": len(both), "same_label_index": len(same),
                 "differ": [{"uid": it["uid"], "ours": it["label_index"], "theirs": theirs[it["uid"]].get("label_index")}
                            for it in both if it not in same][:50],
                 "readable_here_not_extracted": mine_only[:50], "extracted_not_readable_here": theirs_only[:50]}
        write_json(out / "label_crosscheck.json", check)
        print(f"label cross-check vs extraction: {len(same)}/{len(both)} same index; "
              f"{len(mine_only)} only here, {len(theirs_only)} only there")


def load_items(out: Path, split: str) -> list[dict]:
    return [it for it in read_jsonl(out / "items.jsonl") if it["split"] == split]


# ------------------------------------------------------------------ readout

def prompt_tokens(prompt_lens: list[int]):
    """A steering `positions` callable for one right-padded teacher-forced pass: row i's first prompt_lens[i] tokens.
    The hook's own "prompt" mode splits a pass at one length for every row, which fits generation's left-padded
    prefill but not a replay batch, whose rows have their own prompt lengths."""
    lens = torch.as_tensor(prompt_lens, dtype=torch.long)

    def mask(ctx) -> torch.Tensor:
        if ctx.position.shape[0] != len(lens):
            raise ValueError(f"prompt_tokens: {len(lens)} prompt lengths for a batch of {ctx.position.shape[0]}")
        # right padding and one pass from position 0: a row's position is its token index
        return ctx.position < lens.to(ctx.position.device)[:, None]

    return mask


class Replayer:
    """y = logit(far) - logit(near) and label mass at the answer slot, per item, under one edit and request.

    write_span: "all" edits every real token of prompt + reasoning; "prompt" only each row's prompt tokens; "horizon"
    the tokens of the stated horizon; "horizon_last" its last token only (where a patch writes); "from_horizon" the
    horizon's tokens through the prompt's last token; "from_horizon_on" those and the whole reasoning; "after_options" the prompt after its option lines (patching.options_end: no option's delay is
    edited); "after_options_on" that and the whole reasoning. A patch (patching.py) edits its own aligned tokens of the
    span (patching.PATCH_SPANS)."""

    write_span = "all"

    def __init__(self, M: Model, run_dir: Path, bank_dir: Path, thinking: bool, layer: int, batch_size: int = 16,
                 write_span: str = "all"):
        from steer.hooks import steering
        if write_span not in WRITE_SPANS:
            raise ValueError(f"write_span must be one of {WRITE_SPANS}")
        self.steering = steering
        self.M, self.layer, self.batch_size, self.write_span = M, layer, batch_size, write_span
        bank = {r["uid"]: r for r in read_jsonl(bank_dir / "prompts.jsonl")}
        self.resp = last_per_uid(read_jsonl(run_dir / "responses.jsonl"))
        self.bank, self.thinking = bank, thinking
        self._cache, self._horizon, self._options_end = {}, {}, {}

    def prompt_of(self, it):
        """What the model was given for this item (a subclass may return a conversation)."""
        return self.bank[it["uid"]]["text"]

    def horizon_site(self, it):
        """Where the item's stated horizon is in its model input (steer.sites.HorizonSite)."""
        if it["uid"] not in self._horizon:
            text = self.prompt_of(it)
            if not isinstance(text, str):
                raise ValueError("horizon write spans need a plain prompt text, not a conversation")
            self._horizon[it["uid"]] = patching.find_horizon(self.M.tok, self.M.lcm.chat_text(text, self.thinking),
                                                             text, self.bank[it["uid"]]["horizon"])
        return self._horizon[it["uid"]]

    def options_end(self, it) -> int:
        """Index of the item's first token after its option lines (patching.options_end)."""
        if it["uid"] not in self._options_end:
            text = self.prompt_of(it)
            if not isinstance(text, str):
                raise ValueError("option-relative write spans need a plain prompt text, not a conversation")
            self._options_end[it["uid"]] = patching.options_end(
                self.M.tok, self.M.lcm.chat_text(text, self.thinking), text, self.bank[it["uid"]]["labels"])
        return self._options_end[it["uid"]]

    def span_tokens(self, span: str, it, prompt_len: int, seq_len: int) -> list[int]:
        """Token indices of a horizon or option write span in one row of prompt_len prompt + reasoning tokens."""
        n = reasoning_stop(span)
        if span == "from_horizon_on" or n is not None:
            end = seq_len if n is None else min(seq_len, prompt_len + n)
            return list(range(self.horizon_site(it).token_indices[0], end))
        if span == "after_options":
            return list(range(self.options_end(it), prompt_len))
        if span == "after_options_on":
            return list(range(self.options_end(it), seq_len))
        return patching.span_indices(span, self.horizon_site(it), prompt_len)

    def span_positions(self, span: str, rows: list[dict], prompt_lens: list[int], seq_lens: list[int]):
        """The steering `positions` of one pass over `rows` (in batch order) for a write span."""
        if span == "all":
            return "all"
        if span == "prompt":
            return prompt_tokens(prompt_lens)
        return patching.token_mask([self.span_tokens(span, it, n, m) for it, n, m in zip(rows, prompt_lens, seq_lens)])

    @torch.no_grad()
    def source_states(self, items, steps: int, span: str, layer: int, source: str = "scale") -> list[torch.Tensor]:
        """Per item, float32 [positions, d]: layer `layer`'s states (the steering hook's point) at the patch span's
        tokens of the item's prompt with its horizon `steps` steps away (patching.source_horizon: decades of the
        number, or rungs of the unit). Checked: as many positions as the target's."""
        from steer.layers import capture
        seqs, where = [], []
        for it in items:
            text, horizon = self.prompt_of(it), self.bank[it["uid"]]["horizon"]
            new = patching.source_horizon(horizon, steps, source)
            src_text = patching.with_horizon(text, horizon, new)
            chat = self.M.lcm.chat_text(src_text, self.thinking)
            ids = self.M.tok(chat, add_special_tokens=False)["input_ids"]
            pos = patching.span_indices(span, patching.find_horizon(self.M.tok, chat, src_text, new), len(ids))
            # the prompt alone: a prompt that is not an item (delta_basis's fit prompts) has no label_index for seqs
            n_target = len(patching.span_indices(span, self.horizon_site(it),
                                                 len(self.M.prompt_ids(self.prompt_of(it), self.thinking))))
            if len(pos) != n_target:
                raise ValueError(f"{it['uid']}: the source has {len(pos)} {span} tokens, the target {n_target}")
            seqs.append(ids), where.append(pos)
        device, out = self.M.model.device, []
        for s in range(0, len(seqs), self.batch_size):
            chunk = seqs[s: s + self.batch_size]
            ids = torch.zeros(len(chunk), max(map(len, chunk)), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, q in enumerate(chunk):
                ids[i, :len(q)], mask[i, :len(q)] = torch.tensor(q), 1
            with capture(self.M.model, [layer]) as acts:
                self.M.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False, logits_to_keep=1)
            out += [acts[layer][i, where[s + i]].float() for i in range(len(chunk))]
        return out

    def seqs(self, it):
        if it["uid"] not in self._cache:
            p = self.M.prompt_ids(self.prompt_of(it), self.thinking)
            a = self.resp[it["uid"]]["generated_ids"][: it["label_index"]]
            self._cache[it["uid"]] = (p, a)
        return self._cache[it["uid"]]

    def _last_logits(self, seqs: list[list[int]], steer=None) -> torch.Tensor:
        """Next-token logits (float32 [n, vocab]) after each token sequence, batch_size sequences per forward pass.

        Right padding: under the causal mask a row's tokens never attend to the padding after them, and positions stay
        0..len-1, so each row reads as it would alone, up to batched bf16 arithmetic (stage_replay measures that gap).
        The steering hook leaves padding unedited (attention mask 0).
        steer(rows) -> the steering context for one pass over seqs[rows] (in batch order); None: no hook."""
        device = self.M.model.device
        # rows sorted by length, so a batch pads little (thinking replies run from 100 to 4,000 tokens); the
        # readouts go back to the callers' order at the end
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out = []
        for s in range(0, len(order), self.batch_size):
            rows_of_pass = order[s: s + self.batch_size]
            chunk = [seqs[i] for i in rows_of_pass]
            ids = torch.zeros(len(chunk), max(map(len, chunk)), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, q in enumerate(chunk):
                ids[i, :len(q)] = torch.tensor(q)
                mask[i, :len(q)] = 1
            last = (mask.sum(1) - 1).to(device)
            # logits only at the rows' last positions: [rows, rows, vocab], row i's own readout on the diagonal
            with steer(rows_of_pass) if steer else nullcontext():
                lg = self.M.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False,
                                  logits_to_keep=last).logits
            rows = torch.arange(len(chunk), device=lg.device)
            out.append(lg[rows, rows].float())
        sorted_logits = torch.cat(out)
        back = torch.empty(len(order), dtype=torch.long)
        back[torch.tensor(order, dtype=torch.long)] = torch.arange(len(order))
        return sorted_logits[back.to(sorted_logits.device)]

    @staticmethod
    def _readout(items, lg: torch.Tensor):
        """y = logit(far) - logit(near) and label mass p(far) + p(near), per item, from [n, vocab] logits."""
        rows = torch.arange(len(items), device=lg.device)
        far = torch.tensor([it["far_id"] for it in items], device=lg.device)
        near = torch.tensor([it["near_id"] for it in items], device=lg.device)
        pr = torch.softmax(lg, -1)
        y = (lg[rows, far] - lg[rows, near]).cpu().numpy().astype(np.float32)
        mass = (pr[rows, far] + pr[rows, near]).cpu().numpy().astype(np.float32)
        return y, mass

    @torch.no_grad()
    def run_prompted(self, items, sentence: str):
        """y and label mass with `sentence` appended to the prompt and the generated reasoning kept as it was, so the
        prompt is read like an edit is: with the reasoning held fixed (no hook)."""
        seqs = [self.M.prompt_ids(with_sentence(self.prompt_of(it), sentence), self.thinking) + self.seqs(it)[1]
                for it in items]
        return self._readout(items, self._last_logits(seqs))

    @torch.no_grad()
    def run(self, items, edit, x, positions="all"):
        if positions != "all":
            # a batch has one pass but many prompt lengths, so the hook could not tell each row's prompt from its reply
            raise ValueError(f"batched replay supports positions='all' only, not {positions!r}")
        if isinstance(edit, patching.TextEdit):
            # no hook: the rewritten prompt, then the target's own reasoning
            seqs = [self.M.prompt_ids(edit.prompt_text(self.prompt_of(it), self.bank[it["uid"]]["horizon"], x),
                                      self.thinking) + self.seqs(it)[1] for it in items]
            return self._readout(items, self._last_logits(seqs))
        span = self.write_span
        if isinstance(edit, patching.PatchEdit):
            if span not in patching.PATCH_SPANS:
                raise ValueError(f"a patch needs write span horizon or from_horizon, not {span!r}")
            span = patching.PATCH_SPANS[span]
            edit.prepare(self, items, span, self.layer)        # source passes, before (outside) any hook
        pairs = [self.seqs(it) for it in items]
        prompt_lens, seq_lens = [len(p) for p, _ in pairs], [len(p) + len(a) for p, a in pairs]

        def steer(rows):
            batch = [items[i] for i in rows]
            return self.steering(self.M.model, edit, x, self.layer,
                                 self.span_positions(span, batch, [prompt_lens[i] for i in rows],
                                                     [seq_lens[i] for i in rows]), rows=batch)

        return self._readout(items, self._last_logits([p + a for p, a in pairs], steer))

    @torch.no_grad()
    def score_generated(self, items, reasoning: list[list[int]], edit, x, write_span: str):
        """y and label mass as `run` (`unsteered` when edit is None), reading reasoning[i] (token ids up to the label)
        in place of item i's baseline reasoning: a generated trace scored under the edit it was generated with."""
        saved = self._cache, self.write_span
        self._cache = {it["uid"]: (self.M.prompt_ids(self.prompt_of(it), self.thinking), ids)
                       for it, ids in zip(items, reasoning)}
        self.write_span = write_span
        try:
            return self.unsteered(items) if edit is None else self.run(items, edit, x)
        finally:
            self._cache, self.write_span = saved

    @torch.no_grad()
    def unsteered(self, items):
        """y and label mass with no hook, batched as in run."""
        return self._readout(items, self._last_logits([p + a for p, a in map(self.seqs, items)]))

    @torch.no_grad()
    def plain(self, it):
        """Logits with no hook at all (for the zero-edit check)."""
        p, a = self.seqs(it)
        ids = torch.tensor([p + a], device=self.M.model.device)
        return self.M.model(input_ids=ids).logits[0, -1].float()


# ------------------------------------------------------------------ arms

def arm_selected(arm: dict, wanted) -> bool:
    """Whether a list of wanted arms (--arms, a check set's `arms`) names this arm, its family or its method (the
    name before "[" or "@"); None selects every arm."""
    if wanted is None:
        return True
    names = {arm["arm"], arm["family"], arm["arm"].split("[")[0].split("@")[0]}
    return bool(names & set(wanted))


def method_dirs(methods_dir: Path, site: str | None = None) -> dict:
    """method name -> bundle directory, for the bundles in `methods_dir` (at `site` only, if given).

    A methods directory can hold the same method at several sites (the Gemma run bundles each method at the label
    and the prelabel token). Two bundles of one method are refused rather than one silently replacing the other."""
    out, sites = {}, {}
    for d in sorted(methods_dir.iterdir()):
        if not (d / "method.json").exists():
            continue
        meta = json.loads((d / "method.json").read_text())
        if site is not None and meta.get("site") != site:
            continue
        name = meta["method"]
        if name in out:
            sys.exit(f"{methods_dir} has {name} twice ({out[name].name} and {d.name}, sites {sites[name]} and "
                     f"{meta.get('site')}): pass --site to choose one")
        out[name], sites[name] = d, meta.get("site")
    return out


def shuffled_horizons(rows: list[dict], bank: dict, seed: int) -> dict:
    """Grid values permuted within strata of (option order, regime)."""
    rng = np.random.default_rng(seed)
    strata = {}
    for r in rows:
        b = bank[r["uid"]]
        strata.setdefault((b["near_first"], b["regime"]), []).append(r["uid"])
    out = {}
    for uids in strata.values():
        vals = [bank[u]["horizon_grid_value"] for u in uids]
        for u, v in zip(uids, rng.permutation(len(vals))):
            out[u] = vals[v]
    return out


def build_arms(args, cfg: dict) -> list[dict]:
    """Arm specs (no tensors): what to load and at which request. Edits are built lazily in make_edit."""
    md = method_dirs(Path(args.methods), getattr(args, "site", None))   # no site given: no site filter
    arms = []
    for name in PUSH_METHODS + CONTROLS:
        if name in md:
            arms.append({"arm": name, "family": "method" if name in PUSH_METHODS else "control", "kind": "push",
                         "x": cfg["x_push"], "src": str(md[name])})
    for name in COMPARISON_PUSH:
        if name in md:
            arms.append({"arm": name, "family": "comparison", "kind": "push", "x": cfg["x_push"], "src": str(md[name])})
    for name in ("curve-displace", "curve-snap"):
        if name in md:
            arms.append({"arm": name, "family": "method", "kind": "target", "x": cfg["x_shift"], "src": str(md[name])})
    if "curve-snap" in md:
        arms.append({"arm": "curve-snap@0", "family": "control", "kind": "target", "x": 0.0, "src": str(md["curve-snap"]),
                     "single": True})
    K = args.k
    for fam in ("isotropic", "covariance", "real_diff"):
        for i in range(K):
            arms.append({"arm": f"{fam}[{i}]", "family": fam, "kind": "push", "x": cfg["x_push"], "row": i})
    if "curve-displace" in md:
        for i in range(K):
            arms.append({"arm": f"in_span[{i}]", "family": "in_span", "kind": "push", "x": cfg["x_push"], "row": i})
    for base in ("caa", "curve-displace", "curve-snap"):
        if base in md:
            for i in range(K):
                arms.append({"arm": f"shuffled:{base}[{i}]", "family": f"shuffled:{base}",
                             "kind": "push" if base == "caa" else "target",
                             "x": cfg["x_push"] if base == "caa" else cfg["x_shift"], "src": str(md[base]), "seed": i})
    if getattr(args, "prompting", False):
        for name, (plus, minus) in PROMPT_ARMS.items():
            arms.append({"arm": name, "family": "prompting", "kind": "prompt", "x": 1.0, "plus": plus, "minus": minus,
                         **({"single": True} if minus is None else {})})
    if getattr(args, "patch", False):
        arms += patch_arms(md, args.patch_k)
    n6_path = Path(args.out) / "n6.json"
    if n6_path.exists():                     # N6: isotropic draws at the strength that matches the method's damage
        for m, rec in json.loads(n6_path.read_text())["methods"].items():
            for d in rec["draws"]:
                if d["matched"]:
                    arm = {"arm": f"n6:{m}[{d['row']}]", "family": f"n6:{m}", "kind": "push", "x": d["x"], "row": d["row"]}
                    if d["x"] == cfg["x_push"] and d["row"] < K:
                        arm["same_as"] = f"isotropic[{d['row']}]"     # same vector, same strength: reuse, don't replay
                    arms.append(arm)
    return arms


def patch_arms(md: dict, k_null: int) -> list[dict]:
    """The patching arms (patching.py), all at x = ±1 (source horizon one step longer / shorter, --patch-source): the
    text rewrite, the full patch, a subspace patch per bundle in the methods directory (its direction or curve PCs),
    and k_null null bases of each subspace dimension, drawn from the shared covariance-matched draws."""
    from steer.methods import load
    arms = [{"arm": "patch:text", "family": "patch", "kind": "text", "x": 1.0, "basis": "text", "k": None},
            {"arm": "patch:full", "family": "patch", "kind": "patch", "x": 1.0, "basis": "full", "k": None}]
    dims = set()
    for name, d in md.items():
        k = len(patching.method_basis(load(d)))
        arms.append({"arm": f"patch:{name}", "family": "patch", "kind": "patch", "x": 1.0, "basis": name, "k": k,
                     "src": str(d)})
        dims.add(k)
    for k in sorted(dims):
        arms += [{"arm": f"patch-null:k{k}[{i}]", "family": f"patch-null:k{k}", "kind": "patch", "x": 1.0, "k": k,
                  "row": i} for i in range(k_null)]
    return arms


def methods_layer(md: dict) -> int:
    """The one layer of the bundles in a methods directory: every arm is hooked there."""
    layers = {json.loads((d / "method.json").read_text())["layer"] for d in md.values()}
    if len(layers) != 1:
        sys.exit(f"the methods directory must hold bundles at one layer, not {sorted(layers)}")
    return layers.pop()


def typical_norm(method) -> float:
    """The push strength unit at a method's layer and site: in a push bundle's request, and in fit.py's diagnostics
    (fit.json) for a curve bundle."""
    if "typical_norm" in method.meta["request"]:
        return float(method.meta["request"]["typical_norm"])
    return float(json.loads((method.path / "fit.json").read_text())["diagnostics"]["typical_norm"])


class EditFactory:
    def __init__(self, args):
        from steer.edits import LinearEdit
        from steer.methods import load
        self.LinearEdit, self.load = LinearEdit, load
        self.args = args
        # the bank the methods were fitted on: refits and the top-pc basis read its prompts (--fit-bank; by default the
        # bank under test, which differs for a bank of no-horizon twins)
        self.fit_bank = Path(getattr(args, "fit_bank", None) or args.bank)
        self.bank = {r["uid"]: r for r in read_jsonl(self.fit_bank / "prompts.jsonl")}
        md = method_dirs(Path(args.methods), getattr(args, "site", None))
        # the bundle the nulls take their layer, site and strength unit from: CAA, or any bundle when the directory has
        # no CAA (the confirm stage runs the screen's winner alone; its strength comes from screen.py's calibration)
        self.ref = load(md["caa"] if "caa" in md else next(iter(md.values())))
        self.typical_norm = typical_norm(self.ref)
        self.positions = self.ref.positions
        dpath = Path(args.draws)
        self.draws = np.load(dpath / "draws.npz")
        # delta exactly 0 at x = 0 whatever the direction, for the zero-edit check (a curve-snap at 0 is not a no-op)
        self.zero_edit = LinearEdit(self.draws["isotropic"][0].astype(np.float64), self.typical_norm)
        self.span = None
        if "curve-displace" in md:
            arr = np.load(md["curve-displace"] / "arrays.npz")
            U = arr["U"]
            U = U if U.shape[0] < U.shape[1] else U.T
            self.span = np.linalg.qr(U.T)[0].T             # orthonormal rows spanning the curve's subspace
        self._methods = {}
        self._top_pc = None
        self.delta = None             # delta_basis's arrays, set by stage_gencheck when an arm needs them
        self.map_states = None        # rung_states's arrays (the source-free arms' map), set likewise
        self.source = getattr(args, "patch_source", "scale")      # how a patch's source horizon is made

    def top_pc_basis(self) -> np.ndarray:
        """The top PCs of the site's activations at the reference layer, as many as the curve has."""
        if self._top_pc is None:
            if self.span is None:
                raise ValueError("patch:top-pc takes its dimension from a curve-displace bundle, and there is none")
            X = sd.load_activations(Path(self.args.activations), self.ref.layer, self.ref.site,
                                    self.fit_bank / "prompts.jsonl")[0]
            self._top_pc = patching.top_pc_basis(X, self.span.shape[0])
        return self._top_pc

    def method(self, src):
        if src not in self._methods:
            self._methods[src] = self.load(Path(src))
        return self._methods[src]

    def make(self, arm: dict):
        fam = arm["family"]
        if fam in ("method", "control", "comparison"):
            m = self.method(arm["src"])
            return m.edit, m.positions
        if fam in ("isotropic", "covariance", "real_diff") or fam.startswith("n6:"):
            v = self.draws["isotropic" if fam.startswith("n6:") else fam][arm["row"]].astype(np.float64)
            return self.LinearEdit(v, self.typical_norm), self.positions
        if fam == "in_span":
            key = sd.seed_key(self.ref.meta.get("fitted_on", {}).get("model", {}).get("model_id", "model"),
                              self.ref.layer, self.ref.site, "in_span")
            V = sd.normals(sd.stream(key), (self.args.k, self.span.shape[0])) @ self.span
            v = V[arm["row"]] / np.linalg.norm(V[arm["row"]])
            return self.LinearEdit(v, self.typical_norm), self.positions
        if fam == "patch":
            if arm["basis"] == "text":
                return patching.TextEdit(self.source), "all"
            if arm["basis"] == "meandelta":
                return patching.MeanDeltaEdit(self.delta["mean_up"], self.delta["mean_down"]), "all"
            complement = arm["basis"].startswith("complement:")
            if arm["basis"] == "full":
                basis = None
            elif arm["basis"] == "top-pc":
                basis = self.top_pc_basis()
            elif (m := DPC_RE.match(arm["basis"])):
                k = int(m[2])
                if k > len(self.delta["Vt"]):
                    raise ValueError(f"dpc{k}: the delta basis keeps {len(self.delta['Vt'])} directions")
                basis = self.delta["Vt"][:k]
            else:
                basis = patching.method_basis(self.method(arm["src"]))
            return patching.PatchEdit(basis, source=self.source, complement=complement), "all"
        if fam.startswith("patch-null:"):
            basis = patching.draw_basis(self.draws["covariance"], arm["k"], arm["row"])
            return patching.PatchEdit(basis, source=self.source), "all"
        if fam == "sentence":
            return SentenceEdit(*GEN_PROMPT_ARMS[arm["prompt"]]), "all"
        if fam == "sf" or fam.startswith("sf-null:"):
            if fam == "sf":
                if arm["k"] > len(self.delta["Vt"]):
                    raise ValueError(f"dpc{arm['k']}: the delta basis keeps {len(self.delta['Vt'])} directions")
                basis = self.delta["Vt"][:arm["k"]]
            else:
                basis = patching.draw_basis(self.draws["covariance"], arm["k"], arm["row"])
            hmap = patching.HorizonMap(basis, self.map_states["states"], [str(h) for h in self.map_states["horizons"]])
            return patching.SourceFreeEdit(hmap, arm["mode"]), "all"
        if fam.startswith("shuffled:"):
            m = self.method(arm["src"])
            hz = shuffled_horizons(m.fit_uids(), self.bank, seed=1000 + arm["seed"])
            r = m.refit(Path(self.args.activations), self.fit_bank, horizons=hz)
            return r.edit, r.positions
        raise ValueError(fam)


# ------------------------------------------------------------------ stages

def label_mass_health(mass_plus: float, mass_minus: float, mass0: float, ratio: float) -> tuple[float, bool]:
    """Health on the even part of the label mass (P2): (mass(+x) + mass(-x)) / 2 must stay >= ratio * unsteered.
    A mass change that reverses with the sign is steering, not damage: on Qwen3-1.7B, CAA at +x lowered the mass
    as much as -x raised it, and a rule on the smaller of the two stopped calibration at x = 0.02."""
    even = (mass_plus + mass_minus) / 2
    return even, even >= ratio * mass0


def order_balanced_mean(o: np.ndarray, items) -> float:
    """Mean of o over each option order, averaged, so a push toward one label (letter, C1) cancels out."""
    nf = np.array([it["near_first"] for it in items])
    return float((o[nf].mean() + o[~nf].mean()) / 2) if nf.any() and (~nf).any() else float(o.mean())


def order_balanced_se(o: np.ndarray, items) -> float:
    """Standard error of order_balanced_mean(o, items): items differ from each other, so the means are independent."""
    nf = np.array([it["near_first"] for it in items])
    if nf.any() and (~nf).any():
        return float(np.sqrt(o[nf].var(ddof=1) / nf.sum() + o[~nf].var(ddof=1) / (~nf).sum()) / 2)
    return float(o.std(ddof=1) / np.sqrt(len(o)))


def sweep_point(rep: Replayer, items, edit, x: float, positions, mass0: float, min_mass_ratio: float):
    """One strength of a calibration sweep: (row, per-item odd parts). The row holds the order-balanced mean odd effect
    of ±x with its standard error, and the label-mass health (label_mass_health)."""
    yp, mp = rep.run(items, edit, x, positions)
    ym, mm = rep.run(items, edit, -x, positions)
    o = (yp - ym) / 2
    mass, ok = label_mass_health(float(mp.mean()), float(mm.mean()), mass0, min_mass_ratio)
    row = {"x": x, "mean_odd_logit": order_balanced_mean(o, items), "mean_odd_se": order_balanced_se(o, items),
           "even_label_mass": mass, "healthy": ok,
           "label_mass_plus": float(mp.mean()), "label_mass_minus": float(mm.mean())}
    return row, o


SIGN_Z = 2.0    # a sweep row's effect has a sign only when |mean odd| >= SIGN_Z standard errors


def effect_sign(row: dict) -> int:
    """+1 or -1, the sign of the row's mean odd effect, or 0 when the effect is within SIGN_Z standard errors of 0.
    At the grid's smallest x the effect is mostly noise (bf16 rounding alone is ~0.3 logit per item), and its sign
    must not decide which way the method steers."""
    if abs(row["mean_odd_logit"]) < SIGN_Z * row["mean_odd_se"]:
        return 0
    return int(np.sign(row["mean_odd_logit"]))


def reference_sign(rows: list[dict]) -> int:
    """The method's direction along a sweep: the sign of the first row whose effect is clear of noise (0 if none)."""
    return next((s for s in map(effect_sign, rows) if s != 0), 0)


def first_sign_change(rows: list[dict]) -> int | None:
    """Index of the first row whose effect clearly has the sign opposite to reference_sign, or None."""
    reference = reference_sign(rows)
    return next((k for k, row in enumerate(rows) if reference != 0 and effect_sign(row) == -reference), None)


def choose_strength(sweep: list[dict], rule_name: str, target_logit: float) -> tuple[float, str]:
    """The operating strength from a calibration sweep (rows with x, mean_odd_logit, healthy, in increasing x).

    Size, not sign, picks the strength: the sign is a result (a method may steer backwards), reported by analyze.py.
    Never beyond the health bound.
    - "target": the smallest healthy x whose |mean odd| reaches the target; if none does, the largest healthy x.
    - "peak": the largest |mean odd| with the method's sign (reference_sign: the first healthy x whose effect is clear
      of noise) among the healthy x before the first sign change (first_sign_change: a later x clearly of the other
      sign). The effect need not grow with x: on Qwen3-8B (2026-11-25) CAA rose to +0.65 at x = 0.2 and reversed to
      -1.16 at 0.8, and "target" took 0.8 because |-1.16| reaches 1 logit. A sign change along the sweep means the
      edit has gone past what it does at small x, so strengths beyond it are not the method's effect. Effects within
      noise have no sign: they neither set the method's sign nor count as a change. If no healthy x is clear of
      noise, the largest |mean odd| among them."""
    healthy = [row for row in sweep if row["healthy"]]
    if not healthy:
        return sweep[0]["x"], "no healthy x: smallest x"
    if rule_name == "peak":
        reference = reference_sign(healthy)
        if reference == 0:
            best = max(healthy, key=lambda row: abs(row["mean_odd_logit"]))
            return best["x"], "peak: no healthy x clear of noise; largest |mean odd|"
        before_flip = healthy[:first_sign_change(healthy)]
        same_sign = [row for row in before_flip if np.sign(row["mean_odd_logit"]) == reference]
        best = max(same_sign, key=lambda row: abs(row["mean_odd_logit"]))
        return best["x"], "peak: largest |mean odd| among healthy x before the effect changes sign"
    for row in healthy:
        if abs(row["mean_odd_logit"]) >= target_logit:
            return row["x"], "smallest healthy x with |mean odd| >= target"
    return healthy[-1]["x"], "target not reached while healthy: largest healthy x"


def stage_calibrate(args, M, settings, rep: Replayer) -> dict:
    out = Path(args.out)
    if (out / "calibration.json").exists():
        cal = json.loads((out / "calibration.json").read_text())
        # a strength holds for the span it was found at; files from before --write-span were all "all"
        if cal.get("write_span", "all") != args.write_span:
            sys.exit(f"calibration.json was made with write span {cal.get('write_span', 'all')}, "
                     f"not --write-span {args.write_span}")
        return cal
    from steer.methods import load
    caa = load(method_dirs(Path(args.methods), args.site)["caa"])
    rows = caa.fit_uids()
    fold = args.calib_fold
    train = [r["uid"] for r in rows if r["fold"] != fold]
    held = {r["uid"] for r in rows if r["fold"] == fold}
    items = [it for it in load_items(out, "extraction") if it["uid"] in held and it["regime"] in SCORED]
    caa_f = caa.refit(Path(args.activations), Path(args.bank), uids=train)
    _, m0 = rep.run(items, caa_f.edit, 0.0, caa_f.positions)
    mass0 = float(m0.mean())
    sweep, odd_items = [], []
    for x in args.x_grid:
        row, o = sweep_point(rep, items, caa_f.edit, x, caa_f.positions, mass0, args.min_mass_ratio)
        sweep.append(row)
        odd_items.append(o)
        print(f"calibrate: x={x:g} mean odd {row['mean_odd_logit']:+.3f} logits, even label mass "
              f"{row['even_label_mass']:.3f} (unsteered {mass0:.3f}){'' if row['healthy'] else ' UNHEALTHY'} "
              f"on {len(items)} held-out prompts")
    chosen, rule = choose_strength(sweep, args.calib_rule, args.target_logit)
    cal = {"fold": fold, "n_train": len(train), "n_heldout_scored": len(items), "target_logit": args.target_logit,
           "min_mass_ratio": args.min_mass_ratio, "unsteered_label_mass": mass0, "sweep": sweep, "x_push": chosen,
           "rule": rule, "reached_target": rule.startswith("smallest healthy"), "x_shift": args.x_shift,
           "write_span": args.write_span}
    # per-item odd effects of the sweep, for analyze.py's bootstrap of the strength choice; written before
    # calibration.json, whose presence marks the stage as done
    np.savez(out / "calibration_items.npz", x=np.array(args.x_grid, float), odd=np.stack(odd_items),
             healthy=np.array([row["healthy"] for row in sweep]), uids=np.array([it["uid"] for it in items]),
             near_first=np.array([it["near_first"] for it in items]), rule_name=args.calib_rule,
             target_logit=args.target_logit)
    write_json(out / "calibration.json", cal)
    return cal


class Damage:
    """Next-token KL(unedited || edited), averaged over every token of NEUTRAL_TEXTS (N6's damage measure)."""

    def __init__(self, M: Model, layer: int):
        from steer.hooks import steering
        self.steering, self.M, self.layer = steering, M, layer
        dev = M.model.get_input_embeddings().weight.device
        self.ids = [torch.tensor([M.tok(t)["input_ids"]], device=dev) for t in NEUTRAL_TEXTS]
        with torch.no_grad():
            self.ref = [torch.log_softmax(M.model(input_ids=x).logits[0].float(), -1) for x in self.ids]

    @torch.no_grad()
    def kl(self, edit, x: float, positions="all") -> float:
        tot, n = 0.0, 0
        with self.steering(self.M.model, edit, x, self.layer, positions=positions):
            for x_ids, ref in zip(self.ids, self.ref):
                lq = torch.log_softmax(self.M.model(input_ids=x_ids).logits[0].float(), -1)
                tot += float((ref.exp() * (ref - lq)).sum(-1).sum())
                n += ref.shape[0]
        return tot / n

    def pm(self, edit, x: float, positions="all") -> float:
        """Mean of the KL at +x and -x: the damage of a ± pair, as the replay arms use it."""
        return (self.kl(edit, x, positions) + self.kl(edit, -x, positions)) / 2


def match_strength(f, target: float, x0: float, tol: float = N6_TOLERANCE, max_steps: int = 30):
    """A strength x > 0 with f(x) within `tol` (relative) of `target`, for f increasing in x: bracket by doubling or
    halving from x0, then bisect on log x. Returns (x, f(x), matched, steps). Every step costs one evaluation of f."""
    x, steps = x0, 0
    fx = f(x); steps += 1
    lo = hi = None
    while steps < max_steps:
        if abs(fx / target - 1) <= tol:
            return x, fx, True, steps
        if fx < target:
            lo = (x, fx)
            x = x * 2 if hi is None else float(np.sqrt(lo[0] * hi[0]))
        else:
            hi = (x, fx)
            x = x / 2 if lo is None else float(np.sqrt(lo[0] * hi[0]))
        fx = f(x); steps += 1
    return x, fx, abs(fx / target - 1) <= tol, steps


def stage_n6(args, M, settings, cal: dict) -> None:
    """N6: for each method in --n6-methods, rescale the first --n6-k isotropic draws until their damage matches the
    method's at its replay request (x_push for push methods, x_shift for curves). Writes n6.json; the replay stage
    then runs each matched draw at its own strength as the null family n6:<method>."""
    out = Path(args.out)
    if (out / "n6.json").exists():
        return
    fac = EditFactory(args)
    md = method_dirs(Path(args.methods), args.site)
    dmg = Damage(M, fac.ref.layer)
    res, t0 = {}, time.time()
    for m in args.n6_methods:
        if m not in md:
            print(f"n6: no {m} bundle, skipped")
            continue
        meth = fac.method(str(md[m]))
        x_m = cal["x_shift"] if meth.meta["kind"] == "target" else cal["x_push"]
        target = dmg.pm(meth.edit, x_m, meth.positions)
        rec = {"x_method": x_m, "kl_method": target, "draws": []}
        if not target > 0:
            print(f"n6: {m} at x={x_m:g} does no measurable damage (KL {target:.2e}); no N6 family")
            res[m] = rec
            continue
        for i in range(args.n6_k):
            v = fac.draws["isotropic"][i].astype(np.float64)
            edit = fac.LinearEdit(v, fac.typical_norm)
            x, kl, ok, steps = match_strength(lambda z: dmg.pm(edit, z, fac.positions), target, max(cal["x_push"], 1e-3))
            rec["draws"].append({"row": i, "x": x, "kl": kl, "matched": bool(ok), "steps": steps})
        xs = [d["x"] for d in rec["draws"] if d["matched"]]
        print(f"n6: {m} at x={x_m:g}: KL {target:.4f}; {len(xs)}/{args.n6_k} draws matched, strength "
              f"{np.median(xs) if xs else float('nan'):.3g} (median) × typical norm  ({(time.time() - t0) / 60:.1f} min)")
        res[m] = rec
    write_json(out / "n6.json", {"tolerance": N6_TOLERANCE, "damage": "mean next-token KL(unedited || edited) over "
                                 f"{len(NEUTRAL_TEXTS)} neutral texts, mean of +x and -x", "neutral_texts": NEUTRAL_TEXTS,
                                 "draw_family": "isotropic", "methods": res})


def stage_replay(args, M, settings, rep: Replayer, cal: dict, split: str = "verification", keep_arm=None) -> None:
    """keep_arm(arm) -> bool picks the arms to run (default: every arm of build_arms)."""
    out = Path(args.out)
    adir = out / "arms"
    adir.mkdir(exist_ok=True)
    items = load_items(out, split)
    fac = EditFactory(args)
    # unsteered pass and the zero-edit check against a hook-free forward pass (N0)
    if not (adir / "_none.npz").exists():
        y0, m0 = rep.run(items, fac.zero_edit, 0.0, fac.positions)
        n0 = min(args.n0_check, len(items))
        alone = [float(rep.run([it], fac.zero_edit, 0.0, fac.positions)[0][0]) for it in items[:n0]]
        diffs = [a - float(rep.plain(it)[it["far_id"]] - rep.plain(it)[it["near_id"]]) for a, it in zip(alone, items)]
        # the same items inside a padded batch vs alone: the cost of batching, kept apart from the hook check above
        batch_diffs = [float(y0[i]) - a for i, a in enumerate(alone)]
        agrees = float(np.mean([(y > 0) == (it["chosen"] == "far") for y, it in zip(y0, items)]))
        savez_atomic(adir / "_none.npz", y=y0, mass=m0)
        write_json(out / "n0_check.json", {"n_checked": n0, "max_abs_diff_vs_hook_free": max(map(abs, diffs)) if diffs else None,
                                          "max_abs_diff_batched_vs_alone": max(map(abs, batch_diffs)) if batch_diffs else None,
                                          "replay_batch_size": rep.batch_size,
                                          "replay_matches_generated_choice": agrees})
        print(f"N0: zero edit vs hook-free max |diff| {max(map(abs, diffs)) if diffs else float('nan'):.3g}; "
              f"batched vs alone max |diff| {max(map(abs, batch_diffs)) if batch_diffs else float('nan'):.3g} "
              f"(batch {rep.batch_size}); unsteered replay picks the generated label on {agrees:.1%} of items")
    arms = [a for a in build_arms(args, cal) if keep_arm is None or keep_arm(a)]
    with open(out / "arms.jsonl", "w") as f:
        for a in arms:
            f.write(json.dumps(a) + "\n")
    t0 = time.time()
    for n, arm in enumerate(arms):
        path = adir / (hashlib.sha1(arm["arm"].encode()).hexdigest()[:12] + ".npz")
        if path.exists():
            continue
        twin = adir / (hashlib.sha1(arm.get("same_as", "").encode()).hexdigest()[:12] + ".npz")
        if arm.get("same_as") and twin.exists():
            savez_atomic(path, **dict(np.load(twin)))
            print(f"[{n + 1}/{len(arms)}] {arm['arm']} = {arm['same_as']} (same vector and strength)", flush=True)
            continue
        rec = {}
        if arm["family"] == "prompting":
            rec["y_plus"], rec["mass_plus"] = rep.run_prompted(items, PROMPTS[arm["plus"]])
            if not arm.get("single"):
                rec["y_minus"], rec["mass_minus"] = rep.run_prompted(items, PROMPTS[arm["minus"]])
        else:
            edit, positions = fac.make(arm)
            rec["y_plus"], rec["mass_plus"] = rep.run(items, edit, arm["x"], positions)
            if not arm.get("single"):
                rec["y_minus"], rec["mass_minus"] = rep.run(items, edit, -arm["x"], positions)
        savez_atomic(path, **rec)
        el = time.time() - t0
        print(f"[{n + 1}/{len(arms)}] {arm['arm']} x={arm['x']:g}  ({el / 60:.1f} min)", flush=True)


def gen_span(M: Model, thinking: bool, text: str, horizon: str, span: str) -> list[int]:
    """A horizon span's token indices (patching.span_indices: a steering or a patch span) in a prompt's model input,
    for steer.hooks.at_prompt in generation."""
    chat = M.lcm.chat_text(text, thinking)
    n = len(M.tok(chat, add_special_tokens=False)["input_ids"])
    return patching.span_indices(span, patching.find_horizon(M.tok, chat, text, horizon), n)


def gen_positions(M: Model, thinking: bool, texts: list[str], rows: list[dict], span: str):
    """Generation's steering positions for the spans that start at the horizon's first token (from_horizon_on,
    from_horizon_on:<N>) or after the option lines (after_options, after_options_on). The _on spans edit everything
    from there on, the reasoning included (steer.hooks.from_prompt_index; a force-close continuation, whose prefill
    holds the reasoning, is edited from there on too); from_horizon_on:<N> stops after the first N generated tokens
    (a continuation too); after_options edits the prompt only."""
    from steer.hooks import at_prompt, from_prompt_index
    chats = [M.lcm.chat_text(t, thinking) for t in texts]
    n = reasoning_stop(span)
    if span == "from_horizon_on" or n is not None:
        starts = [patching.find_horizon(M.tok, c, t, r["horizon"]).token_indices[0] for c, t, r in zip(chats, texts, rows)]
    else:
        starts = [patching.options_end(M.tok, c, t, r["labels"]) for c, t, r in zip(chats, texts, rows)]
    if span in ON_SPANS:
        return from_prompt_index(starts)
    lens = [len(M.tok(c, add_special_tokens=False)["input_ids"]) for c in chats]
    if n is not None:
        return from_prompt_index(starts, stops=[length + n for length in lens])
    return at_prompt([range(s, length) for s, length in zip(starts, lens)])


def names_horizon(reasoning: str, horizon: str) -> bool:
    """Whether the reasoning writes this horizon ("1 year" does not match "11 years" or "0.1 year"). A number with a
    time unit also matches its hyphen, singular and capitalised forms ("1.79-decade", "1.79 Decades"), which the
    reasoning uses as often as the stated form (trace_edit.mentions); a phrase must match as written."""
    number, _, unit = horizon.partition(" ")
    if re.fullmatch(r"\d+(?:\.\d+)?", number) and unit.lower() in trace_edit.SINGULAR:
        rung = trace_edit.SINGULAR[unit.lower()]
        return any(m.rung == rung for m in trace_edit.mentions(reasoning, number))
    return re.search(rf"(?<![\d.,]){re.escape(horizon)}", reasoning) is not None


GEN_NULL_RE = re.compile(r"(isotropic|covariance|real_diff)\[(\d+)\]$")
GEN_PATCH_NULL_RE = re.compile(r"patch-null:k(\d+)\[(\d+)\]$")
GEN_SHUFFLED_RE = re.compile(r"shuffled:([\w-]+)\[(\d+)\]$")
DPC_RE = re.compile(r"(complement:)?dpc(\d+)$")      # patch:dpc<k>, patch:complement:dpc<k> (delta_basis)
SF_RE = re.compile(r"sf:(set|shift):dpc(\d+)$")                # source-free edit in the top k delta directions
SF_NULL_RE = re.compile(r"sf-null:(set|shift):k(\d+)\[(\d+)\]$")   # ... in covariance-matched random k-dim bases


def parse_gen_arm(entry: str, md: dict, cal: dict, default_span: str):
    """(label, spec, kind, x, span) of one --gen-arms entry, or None if it names nothing known. An entry is
    name[@span][=x]: @span overrides --write-span for this arm (a horizon steering arm and a from_horizon one in one
    run), =x its strength (else the calibrated one; patches run at 1). name: a bundle's method (caa, curve-displace),
    isotropic[i] / covariance[i] / real_diff[i], shuffled:<method>[i] (the replay's shuffled-label refit i),
    patch:text, patch:full, patch:top-pc, patch:<method>, patch:complement:<method> (the full patch minus the
    method's subspace), patch:dpc<k> / patch:complement:dpc<k> (the top k directions of the patch's own changes,
    delta_basis), patch:meandelta (its mean change, added), or patch-null:k<k>[i]; sf:<set|shift>:dpc<k> (the
    source-free edit, patching.SourceFreeEdit, x = rungs) and its nulls sf-null:<mode>:k<k>[i]; prompt:<name>
    (GEN_PROMPT_ARMS: a sentence appended, regenerated; "single" if it has no -x sentence). spec is
    EditFactory.make's arm dict; kind is "push", "target", "text", "patch" or "prompt"."""
    label, _, x_text = entry.partition("=")
    name, _, span = label.partition("@")
    span = span or default_span
    if span not in WRITE_SPANS and reasoning_stop(span) is None:
        raise ValueError(f"{entry}: unknown write span {span!r}")    # gen_edit would steer its default positions
    if (m := GEN_NULL_RE.match(name)):
        spec, kind, x = {"family": m[1], "row": int(m[2])}, "push", cal["x_push"]
    elif name == "patch:text":
        spec, kind, x = {"family": "patch", "basis": "text"}, "text", 1.0
    elif name.startswith("patch:") and (name[6:] == "meandelta" or DPC_RE.match(name[6:])):
        spec, kind, x = {"family": "patch", "basis": name[6:]}, "patch", 1.0
    elif name.startswith("patch:") and (name[6:] in ("full", "top-pc") or name[6:] in md):
        spec = {"family": "patch", "basis": name[6:], **({"src": str(md[name[6:]])} if name[6:] in md else {})}
        kind, x = "patch", 1.0
    elif name.startswith("patch:complement:") and name[17:] in md:
        spec, kind, x = {"family": "patch", "basis": name[6:], "src": str(md[name[17:]])}, "patch", 1.0
    elif (m := GEN_SHUFFLED_RE.match(name)) and m[1] in md:
        spec = {"family": f"shuffled:{m[1]}", "src": str(md[m[1]]), "seed": int(m[2])}
        kind = "target" if m[1].startswith("curve") else "push"
        x = cal["x_shift"] if kind == "target" else cal["x_push"]
    elif (m := GEN_PATCH_NULL_RE.match(name)):
        spec, kind, x = {"family": f"patch-null:k{m[1]}", "k": int(m[1]), "row": int(m[2])}, "patch", 1.0
    elif (m := SF_RE.match(name)):
        spec, kind, x = {"family": "sf", "mode": m[1], "k": int(m[2])}, "patch", 1.0
    elif (m := SF_NULL_RE.match(name)):
        spec = {"family": f"sf-null:{m[1]}:k{m[2]}", "mode": m[1], "k": int(m[2]), "row": int(m[3])}
        kind, x = "patch", 1.0
    elif name.startswith("prompt:") and name[7:] in GEN_PROMPT_ARMS:
        spec = {"family": "sentence", "prompt": name[7:], **({"single": True} if GEN_PROMPT_ARMS[name[7:]][1] is None
                                                             else {})}
        kind, x = "prompt", 1.0
    elif name in md:
        spec = {"family": "control" if name in CONTROLS else "method", "src": str(md[name])}
        kind = "target" if name.startswith("curve") else "push"
        x = cal["x_shift"] if kind == "target" else cal["x_push"]
    else:
        return None
    if x_text and (spec["family"] in ("sf", "sentence") or spec["family"].startswith("sf-null:")):
        label = entry           # x counts rungs there: "sf:set:dpc4@horizon=2" is another arm than its +-1 one
    return label, spec, kind, float(x_text) if x_text else x, span


def check_gen_strengths(arms: list[tuple], out: Path) -> None:
    """Refuse --gen-arms that would put two strengths under one name. A push arm's label leaves out its =x
    (caa@horizon=1.6 writes caa@horizon), and the stage skips an arm whose traces exist, so caa@horizon and
    caa@horizon=1.6 in one call, or a rerun at a new strength into the same --out, would read the first strength's
    traces as the second's. arms: (label, spec, kind, x, span) per signed arm; out: the gencheck directory."""
    seen = {}
    for name, _, _, x, _ in arms:
        if name in seen:
            raise ValueError(f"--gen-arms: {name} at x = {seen[name]} and at x = {x}; run the second into another --out")
        seen[name] = x
        done = read_jsonl(out / f"{name}.jsonl") if (out / f"{name}.jsonl").exists() else []
        if done and done[0].get("x", x) != x:          # files from before rows carried x: no check
            raise ValueError(f"{out / name}.jsonl was generated at x = {done[0]['x']}, not {x}; "
                             "use another --out or move it away")


def force_close(M, texts: list[str], ids: list[list[int]], end_think: int | None, close: list[int],
                thinking: bool, edit_block=lambda rows: nullcontext(), chunk: int | None = None) -> list[bool]:
    """Greedy traces can loop until the token cap, and dropping them biases y. So, as exp20 (model_io._generate_rows)
    does, every trace whose thinking never closed gets `close` appended and its answer generated greedily from there
    (M.continue_greedy, inside edit_block(row indices): the generation's edit, for those rows only), `chunk` rows per
    pass (None: all at once; the prefill of many capped traces is what runs out of memory). Extends ids in place;
    returns which rows were forced."""
    todo = [i for i, g in enumerate(ids) if thinking and end_think is not None and end_think not in g]
    step = chunk or max(1, len(todo))
    for s in range(0, len(todo), step):
        part = todo[s: s + step]
        with edit_block(part):
            tails = M.continue_greedy([M.prompt_ids(texts[i], thinking) + ids[i] + close for i in part],
                                      FORCED_ANSWER_TOKENS)
        for i, tail in zip(part, tails):
            ids[i] = ids[i] + close + tail
    return [i in todo for i in range(len(ids))]


DPC_KEEP = 64                     # directions delta_basis keeps (the rank sweep uses up to 16)


def delta_basis(rep, uids: list[str], span: str, layer: int) -> dict:
    """The patch's own changes on the given prompts: per prompt, at `span` (horizon_last: the unit token) and `layer`,
    d+ = state with the unit one rung up - state as stated, and d- the same one rung down. Returns the top DPC_KEEP
    right singular vectors of every d+ and d- row with all singular values (patching.delta_svd), the mean d+ and d-
    per position (patching.MeanDeltaEdit), the span and layer, and the prompts used and skipped (a horizon with no
    unit rung above or below it, "5 seconds" down or "2 centuries" up, has no source)."""
    ups, downs, used, skipped = [], [], [], []
    for uid in uids:
        try:
            target, up, down = [rep.source_states([{"uid": uid}], steps, span, layer, "unit")[0] for steps in (0, 1, -1)]
        except ValueError as e:
            skipped.append(f"{uid}: {e}")
            continue
        ups.append((up - target).cpu().numpy())
        downs.append((down - target).cpu().numpy())
        used.append(uid)
    if not used:
        raise ValueError(f"delta_basis: none of {len(uids)} prompts has a unit rung above and below it")
    Vt, S = patching.delta_svd(np.concatenate(ups + downs), DPC_KEEP)
    return {"Vt": Vt, "S": S, "mean_up": np.mean(ups, axis=0), "mean_down": np.mean(downs, axis=0), "span": span,
            "layer": layer, "uids": used, "skipped": skipped}


def delta_basis_file(args, rep, fac, span: str) -> dict:
    """delta_basis at the methods' layer, read from --delta-basis (default <out>/delta_basis.npz), or else computed
    on the reference bundle's fit prompts and saved there. Those prompts are held out from the verification items
    (on T0 no prompt and no horizon in common), and a transfer bank reads T0's file through --delta-basis."""
    path = Path(getattr(args, "delta_basis", None) or Path(args.out) / "delta_basis.npz")
    if not path.exists():
        with weights_in(rep.M.model, args.replay_dtype):
            d = delta_basis(rep, [r["uid"] for r in fac.ref.fit_uids()], span, fac.ref.layer)
        np.savez(path, **{name: np.asarray(v) for name, v in d.items()})
        share = np.cumsum(d["S"] ** 2) / np.sum(d["S"] ** 2)
        print(f"delta basis: {len(d['uids'])} prompts ({len(d['skipped'])} skipped); share of the change in the top "
              + ", ".join(f"{k}: {share[k - 1]:.2f}" for k in (1, 2, 4, 8, 16) if k <= len(share)))
    d = dict(np.load(path))
    if (str(d["span"]), int(d["layer"])) != (span, fac.ref.layer):
        raise ValueError(f"{path} is at ({d['span']}, L{d['layer']}), the arms at ({span}, L{fac.ref.layer})")
    return d


MAP_STEPS = (-2, -1, 0, 1, 2)      # unit rungs the source-free map is fitted on (its arms write up to +-2)


def rung_states(rep, uids: list[str], span: str, layer: int, steps=MAP_STEPS) -> dict:
    """The fit prompts' states at `span` (horizon_last) and `layer` with their horizon moved each of `steps` unit rungs
    (0: as stated), for patching.HorizonMap: states [n, d] float32 and the horizon each states, one row per prompt and
    step that has such a rung ("5 seconds" has none below). One forward pass per prompt and step, as delta_basis."""
    states, horizons, used = [], [], []
    for steps_away in steps:
        todo = []
        for uid in uids:
            try:
                todo.append((uid, patching.unit_stepped_horizon(rep.bank[uid]["horizon"], steps_away)))
            except ValueError:
                continue
        got = rep.source_states([{"uid": u} for u, _ in todo], steps_away, span, layer, "unit")
        states += [g[0].cpu().numpy() for g in got]
        horizons += [h for _, h in todo]
        used += [f"{u}{steps_away:+d}" for u, _ in todo]
    return {"states": np.stack(states).astype(np.float32), "horizons": np.array(horizons), "rows": np.array(used),
            "span": span, "layer": layer}


def map_states_file(args, rep, fac, span: str) -> dict:
    """rung_states at the methods' layer on the reference bundle's fit prompts (held out from the verification items,
    as delta_basis_file's), read from --map-states (default <out>/map_states.npz) or computed and saved there."""
    path = Path(getattr(args, "map_states", None) or Path(args.out) / "map_states.npz")
    if not path.exists():
        with weights_in(rep.M.model, args.replay_dtype):
            d = rung_states(rep, [r["uid"] for r in fac.ref.fit_uids()], span, fac.ref.layer)
        np.savez(path, **d)
        print(f"map states: {len(d['horizons'])} prompt-rungs at {span}, L{fac.ref.layer}")
    d = dict(np.load(path))
    if (str(d["span"]), int(d["layer"])) != (span, fac.ref.layer):
        raise ValueError(f"{path} is at ({d['span']}, L{d['layer']}), the arms at ({span}, L{fac.ref.layer})")
    return d


def stage_gencheck(args, M, settings, cal: dict, rep: Replayer) -> None:
    """Generation on a subset of verification pairs: none (regenerated, the reference), and each of --gen-arms at +-x
    (parse_gen_arm: a bundle's method, random directions, text rewrite, patches and their nulls). Write span "prompt"
    edits the prefill pass only; "horizon" / "from_horizon" the horizon's prompt tokens (through the prompt's end);
    patches take horizon / from_horizon and write the aligned tokens (patching.PATCH_SPANS), in the prefill only.

    A trace whose thinking never closed is force-closed and answered (force_close; `forced` in its row). Each arm's
    traces go to gencheck/traces/<arm>.s<sample>.jsonl. Every trace is then teacher-forced under the edit it was
    generated with, and y = logit(far) - logit(near) at its answer slot is read (Replayer.score_generated), in
    --replay-dtype weights."""
    from steer.hooks import at_prompt, steering
    out = Path(args.out) / "gencheck"
    out.mkdir(exist_ok=True)
    items = load_items(Path(args.out), "verification")
    pairs = {}
    for it in items:
        pairs.setdefault(it["pair_id"], []).append(it)
    full = [p for p in sorted(pairs) if len(pairs[p]) == 2]
    # every step-th complete pair, starting at --gen-pair-offset: distinct offsets below step give disjoint sets
    # (choose on one, confirm on another)
    step = max(1, len(full) // args.gen_pairs)
    pick = [p for i, p in enumerate(full) if i % step == args.gen_pair_offset % step][: args.gen_pairs]
    if getattr(args, "gen_pair_ids", None):            # or the pairs a file names, in its order
        by_name = {str(p): p for p in full}
        wanted = Path(args.gen_pair_ids).read_text().split()
        missing = [p for p in wanted if p not in by_name]
        if missing:
            raise ValueError(f"--gen-pair-ids: no complete verification pair {missing[:5]}")
        pick = [by_name[p] for p in wanted]
    sub = [it for p in pick for it in pairs[p]]
    bank = {r["uid"]: r for r in read_jsonl(Path(args.bank) / "prompts.jsonl")}
    fac = EditFactory(args)
    md = method_dirs(Path(args.methods), args.site)
    arms = [("none", None, "none", 0.0, args.write_span)]
    for entry in args.gen_arms:
        parsed = parse_gen_arm(entry, md, cal, args.write_span)
        if parsed is not None:
            label, spec, kind, x, span = parsed
            arms += [(f"{label}+", spec, kind, x, span)]
            if not spec.get("single"):
                arms += [(f"{label}-", spec, kind, -x, span)]
    check_gen_strengths(arms, out)
    delta_spans = {patching.PATCH_SPANS.get(span, span) for _, spec, _, _, span in arms
                   if spec is not None and (spec.get("basis") == "meandelta" or DPC_RE.match(spec.get("basis", ""))
                                            or spec["family"] == "sf")}
    if len(delta_spans) > 1:
        raise ValueError(f"the delta basis is read at one span, and these arms need {sorted(delta_spans)}")
    if delta_spans:
        fac.delta = delta_basis_file(args, rep, fac, delta_spans.pop())
    map_spans = {patching.PATCH_SPANS.get(span, span) for _, spec, _, _, span in arms
                 if spec is not None and (spec["family"] == "sf" or spec["family"].startswith("sf-null:"))}
    if len(map_spans) > 1:
        raise ValueError(f"the source-free map is read at one span, and these arms need {sorted(map_spans)}")
    if map_spans:
        fac.map_states = map_states_file(args, rep, fac, map_spans.pop())
    end_think = M.end_think_id()
    decodings = gen_decodings(settings["decoding"], args.gen_samples, args.gen_greedy)
    if len(decodings) < args.gen_samples and not args.gen_greedy:
        print(f"gencheck: the baseline run is greedy, so one pass (not {args.gen_samples}): extra samples would be identical")
    built = {}                                   # the last arm's edit: a patch's source states are kept for both signs

    def edit_of(spec, span):
        # keyed by span too: a patch's sources are read over its span, so patch:full@horizon cannot reuse patch:full's
        key = json.dumps([spec, span], sort_keys=True)
        if key not in built:
            built.clear()
            edit, positions = fac.make(spec)
            if isinstance(edit, patching.PatchEdit):
                if span not in patching.PATCH_SPANS:
                    raise ValueError(f"a patch needs write span horizon or from_horizon, not {span!r}")
                edit.prepare(rep, sub, patching.PATCH_SPANS[span], fac.ref.layer)
            built[key] = (edit, positions)
        return built[key]

    def gen_edit(edit, spec, x, span, texts, batch):
        """The steering block one generation batch runs in (nullcontext for no edit or a text rewrite). Positions are
        prompt token indices, so a continuation pass (prompt + reasoning as its prefill) edits the same prompt states
        as the first pass; span "prompt" is the whole prompt, not every prefill token, for that reason."""
        if edit is None or isinstance(edit, patching.TextEdit):
            return nullcontext()
        positions = edit_of(spec, span)[1]
        is_patch = isinstance(edit, patching.PatchEdit)
        token_span = patching.PATCH_SPANS[span] if is_patch else span
        if span == "prompt" and not is_patch:
            positions = at_prompt([range(len(M.prompt_ids(t, settings["thinking"]))) for t in texts])
        elif token_span in ("horizon", "from_horizon", "horizon_last", "from_horizon_last"):
            positions = at_prompt([gen_span(M, settings["thinking"], t, bank[it["uid"]]["horizon"], token_span)
                                   for t, it in zip(texts, batch)])
        elif token_span in ("from_horizon_on", "after_options", "after_options_on") or reasoning_stop(token_span) is not None:
            positions = gen_positions(M, settings["thinking"], texts, [bank[it["uid"]] for it in batch], token_span)
        return steering(M.model, edit, x, fac.ref.layer, positions=positions, rows=[{"uid": it["uid"]} for it in batch])

    # model_io.CLOSE_TEXT "\n</think>\n\n", with this model's end-of-thinking token
    close = (M.tok.encode("\n", add_special_tokens=False) + [end_think] + M.tok.encode("\n\n", add_special_tokens=False)
             if end_think is not None else [])
    traces = out / "traces"
    traces.mkdir(exist_ok=True)

    scoring_built = {}                           # the same patch, its sources read under the scoring weights

    def scoring_edit(spec, span, edit):
        """The edit a trace is scored with, called inside weights_in(--replay-dtype). A patch gets its sources re-read
        under those weights: bf16 sources in an fp32 readout add ~0.3 logit of noise per item, the size of the
        curve-vs-null gap. Any other edit is used as generated."""
        if not isinstance(edit, patching.PatchEdit):
            return edit
        key = json.dumps([spec, span], sort_keys=True)
        if key not in scoring_built:
            scoring_built.clear()
            scoring_built[key] = edit.fresh()
            scoring_built[key].prepare(rep, sub, patching.PATCH_SPANS[span], fac.ref.layer)
        return scoring_built[key]

    for name, spec, kind, x, span in arms:
        path = out / f"{name}.jsonl"
        if path.exists():
            continue
        rows = []
        t0 = time.time()
        edit = edit_of(spec, span)[0] if spec is not None else None
        for k, dec in enumerate(decodings):
            generated, forced, capped, prompts, reasoning, sample_rows = [], [], [], [], [], []
            for s in range(0, len(sub), args.gen_batch):
                batch = sub[s: s + args.gen_batch]
                texts = [bank[it["uid"]]["text"] for it in batch]
                gen_args = dict(thinking=settings["thinking"], max_new_tokens=settings["max_new_tokens"], decoding=dec)
                if isinstance(edit, patching.TextEdit):
                    texts = [edit.prompt_text(t, bank[it["uid"]]["horizon"], x) for t, it in zip(texts, batch)]
                with gen_edit(edit, spec, x, span, texts, batch):
                    reps = M.lcm.generate(texts, **gen_args)
                ids = [list(getattr(r, "generated_ids", []) or []) for r in reps]
                capped += [len(g) >= settings["max_new_tokens"] for g in ids]
                forced += force_close(M, texts, ids, end_think, close, settings["thinking"],
                                      lambda rows: gen_edit(edit, spec, x, span, [texts[i] for i in rows],
                                                            [batch[i] for i in rows]),
                                      chunk=getattr(args, "force_batch", None))
                generated += ids
                prompts += texts
            write_jsonl_atomic(traces / f"{name}.s{k}.jsonl",
                               [{"uid": it["uid"], "sample": k, "forced": f, "prompt": t, "ids": g,
                                 "text": M.tok.decode(g, skip_special_tokens=False)}
                                for it, f, t, g in zip(sub, forced, prompts, generated)])
            for it, ids, was_forced, was_capped in zip(sub, generated, forced, capped):
                idx, what = locate_label(M.tok, ids, end_think, settings["thinking"]) if ids else (None, "no ids")
                b = bank[it["uid"]]
                chars = [lab[0].lower() for lab in b["labels"]]
                far_char = chars[1] if b["near_first"] else chars[0]
                think = M.tok.decode(ids[: ids.index(end_think)] if end_think in ids else ids)
                # the horizon the arm stands for (a patch's source, a text or sentence arm's, a source-free edit's
                # target; a push's is the +-1 source by convention); the noop has none, so an off-ladder horizon
                # (open) can still run it
                if not b["horizon"] or x == 0:
                    source = None
                elif hasattr(edit, "target"):
                    source = edit.target(b["horizon"], x)
                else:
                    source = patching.source_horizon(b["horizon"], 1 if x > 0 else -1, fac.source)
                reasoning.append(None if idx is None else ids[:idx])
                sample_rows.append({"uid": it["uid"], "arm": name, "family": spec["family"] if spec else "none", "kind": kind,
                             "k": edit.k if isinstance(edit, patching.PatchEdit) else None,
                             "x": x, "span": span, "sample": k, "seed": dec.seed, "parsed": idx is not None,
                             "label": what if idx is not None else None,
                             "chose_far": (what == far_char) if idx is not None else None,
                             "reason": None if idx is not None else what,
                             "n_generated": len(ids), "hit_cap": was_capped, "forced": was_forced,
                             "names_original": names_horizon(think, b["horizon"]) if b["horizon"] else None,
                             "target": source,
                             "names_source": names_horizon(think, source) if x != 0 and source else None, "y": None})
            scored = [i for i, r in enumerate(reasoning) if r is not None]
            if scored:
                with weights_in(M.model, args.replay_dtype):
                    y, _ = rep.score_generated([sub[i] for i in scored], [reasoning[i] for i in scored],
                                               scoring_edit(spec, span, edit), x, span)
                for i, v in zip(scored, y):
                    sample_rows[i]["y"] = float(v)
            rows += sample_rows
        write_jsonl_atomic(path, rows)
        ok = [r for r in rows if r["parsed"]]
        print(f"gencheck {name}: {len(ok)}/{len(rows)} parsed ({sum(r['forced'] for r in rows)} force-closed), P(far) "
              f"{np.mean([r['chose_far'] for r in ok]) if ok else float('nan'):.2f}, mean y "
              f"{np.mean([r['y'] for r in ok]) if ok else float('nan'):+.2f}, {(time.time() - t0) / 60:.1f} min")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stages", nargs="+", choices=["items", "calibrate", "n6", "replay", "gencheck"])
    p.add_argument("--bank", required=True), p.add_argument("--run", required=True)
    p.add_argument("--activations", required=True), p.add_argument("--methods", required=True)
    p.add_argument("--draws", required=True), p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=sd.K_GEN, help="draws per null family (rows [:k] of the shared draws)")
    p.add_argument("--x-grid", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
    p.add_argument("--target-logit", type=float, default=1.0)
    p.add_argument("--calib-rule", choices=["target", "peak"], default="target",
                   help="target: smallest healthy x reaching --target-logit (else the largest healthy x); "
                        "peak: the healthy x with the largest |mean odd|, stopping at the first sign change; the "
                        "method's sign is that of the first x whose effect is 2 standard errors from 0, and effects "
                        "within that noise never count as a change (choose_strength)")
    p.add_argument("--min-mass-ratio", type=float, default=MIN_MASS_RATIO,
                   help="health bound: the even part of the label mass, (mass(+x) + mass(-x)) / 2, must stay >= this "
                        "fraction of the unsteered mass")
    p.add_argument("--extraction-index", help="extract.py's index.jsonl, to cross-check our label locator")
    p.add_argument("--x-shift", type=float, default=1.0, help="request for target methods, decades")
    p.add_argument("--calib-fold", type=int, default=0)
    p.add_argument("--n0-check", type=int, default=8)
    p.add_argument("--gen-pairs", type=int, default=16), p.add_argument("--gen-batch", type=int, default=8)
    p.add_argument("--gen-pair-offset", type=int, default=0, help="which residue of the pair stride to take (0: as before)")
    p.add_argument("--fit-bank", help="the bank the methods were fitted on, for shuffled-label refits (default: --bank)")
    p.add_argument("--keep-no-horizon", action="store_true",
                   help="items: keep no_horizon prompts (a bank of no-horizon twins, prompt_bank/tools/"
                        "make_nohorizon_twins.py); they have no switch point and take no horizon write span")
    p.add_argument("--replay-batch", type=int, default=16, help="prompts per teacher-forced replay pass")
    p.add_argument("--replay-dtype", default="float32", choices=["float32", "bfloat16"],
                   help="weights during calibrate and replay (weights_in); float32 takes 4 bytes per parameter "
                        "(an 8B model: 32 GB), so bfloat16 on a smaller GPU, at ~0.3 logit of rounding per item")
    p.add_argument("--prompting", action="store_true",
                   help="also replay the prompting baseline (PROMPTS: disposition and shift pairs, neutral sentence)")
    p.add_argument("--patch", action="store_true",
                   help="also replay the patching arms (patching.py; write span horizon or from_horizon): text "
                        "rewrite, full patch, a subspace patch per bundle, and --patch-k null bases per dimension")
    p.add_argument("--patch-k", type=int, default=9, help="null bases per subspace dimension (covariance draws)")
    p.add_argument("--patch-source", default="unit", choices=sorted(patching.SOURCES),
                   help="the text and patch arms' source horizon: the unit one rung up or down (unit, the default: "
                        "'7 years' -> '7 decades' / '7 months', so every phrase token lines up), or the number "
                        "times 10^±1 (scale: changes digit tokens a horizon-last patch cannot reach; thinking on, "
                        "patch:full moved odd y +0.25 with scale against +6.34 with unit, REPORT_2026-11-29b)")
    p.add_argument("--arms", nargs="+", help="replay only these arms, families or methods (e.g. caa curve-snap "
                                             "covariance); default every arm")
    p.add_argument("--gen-arms", nargs="+", default=["caa", "isotropic[0]", "curve-displace"],
                   help="arms of the generation check, each at +-x, beside the unsteered one (parse_gen_arm): "
                        "caa, curve-displace, covariance[0], caa@horizon=1.6 (own span and strength), patch:text, "
                        "patch:full, patch:top-pc, patch:curve-displace, patch-null:k8[0]")
    p.add_argument("--map-states", help="the source-free arms' map states (map_states_file; default "
                                        "<out>/map_states.npz, computed there if missing)")
    p.add_argument("--gen-pair-ids", help="a file of verification pair ids (whitespace-separated) for the generation "
                                          "check, in place of --gen-pairs / --gen-pair-offset")
    p.add_argument("--force-batch", type=int, help="rows per force-close continuation pass (default: all at once)")
    p.add_argument("--delta-basis", help="the patch:dpc<k> / patch:meandelta basis file (delta_basis_file; default "
                                         "<out>/delta_basis.npz, computed there if missing)")
    p.add_argument("--site", help="use only bundles fitted at this site (label, prelabel, ...); required when the "
                                  "methods directory holds a method at several sites")
    p.add_argument("--n6-methods", nargs="+", default=["caa", "curve-displace"],
                   help="methods that get a damage-matched null family (N6)")
    p.add_argument("--n6-k", type=int, default=sd.K_GEN, help="draws per N6 family (rows [:k] of the isotropic draws)")
    p.add_argument("--gen-greedy", action="store_true",
                   help="generation check decodes greedily whatever the baseline run did (one pass per arm), so arms "
                        "differ only by their edit")
    p.add_argument("--gen-samples", type=int, default=1,
                   help="generation check on a sampled baseline: passes per arm, seeds seed..seed+n-1 (greedy: 1)")
    p.add_argument("--write-span", choices=WRITE_SPANS,
                   help="tokens every edit writes to (calibrate, replay, gencheck): all = prompt and reasoning; "
                        "prompt = each prompt's own tokens (in generation: the prefill pass). Default: prompt with "
                        "thinking on, all with it off (default_write_span)")
    p.add_argument("--tf32", action="store_true", help="TF32 matmuls on CUDA (faster, less precise float32)")
    args = p.parse_args(argv)
    if args.tf32:
        set_tf32(True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = run_settings(Path(args.run))
    args.write_span = args.write_span or default_write_span(settings["thinking"])
    write_json(out / "settings.json", {"args": vars(args), "run": settings})
    M = Model(settings["model_id"])
    layer = methods_layer(method_dirs(Path(args.methods), args.site))
    rep = Replayer(M, Path(args.run), Path(args.bank), settings["thinking"], layer, args.replay_batch, args.write_span)
    if "items" in args.stages:
        build_items(args, M, settings)
    cal = None
    # N6 measures damage in the replay's dtype, so the strengths it matches are the ones the replay then runs
    with weights_in(M.model, args.replay_dtype):
        if {"calibrate", "n6", "replay", "gencheck"} & set(args.stages):
            cal = stage_calibrate(args, M, settings, rep)
        if "n6" in args.stages:
            stage_n6(args, M, settings, cal)
        if "replay" in args.stages:
            stage_replay(args, M, settings, rep, cal, keep_arm=partial(arm_selected, wanted=args.arms))
    if "gencheck" in args.stages:
        stage_gencheck(args, M, settings, cal, rep)


if __name__ == "__main__":
    main()
