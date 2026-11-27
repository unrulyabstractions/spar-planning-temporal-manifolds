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


def build_items(lcm, bank: dict, limit: int | None) -> list[dict]:
    items = []
    recs = [r for r in bank.values() if r["split"] == "verification"][:limit]
    for rec in recs:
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
                "selection_half": C.selection_half(rec), "donors": {}}
        a, b = horizon_char_span(rec["text"], rec["horizon"])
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
    items = build_items(lcm, bank, args.limit)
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
        (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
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

    meta["finished_utc"] = utc_now()
    meta["n_prompt_passes"] = run.n_passes
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
