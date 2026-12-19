"""Edits at the tokens that state the horizon, thinking off: donor patches, fitted directions, centroids.

    python steer_horizon.py --model google/gemma-4-31B-it --out results/gemma_nothink --stages patch generate
    python steer_horizon.py --model google/gemma-4-31B-it --out results/gemma_nothink --stages centroids \
        --site-layers 20 26 --tag 9a --absolute --extra-arms --controls 20 --meta-out meta_9a.json

Every run first prepares, then runs the stages asked for (--stages). Rows already in the output are skipped, so a
stopped run resumes, and a later process can add stages to the same directory (give it its own --meta-out).

Preparation (always):

  items     the bank's verification prompts (--split) as items (steer/items.py), with donor prompts: the same text with
            another horizon number written in the same tokens. Written to items.jsonl. --template renders the
            prompts in another wording; the bank is not changed.
  base      unedited greedy generation of every item. The reply's opening tokens ("I choose:") and the label tokens
            are read from these replies, per label style (steer/readout.py: read_openings).
  readout0  the readout y = logit(far label) - logit(near label) after the opening, unedited: every item and every
            donor prompt (what the text itself does); and the activations at the horizon's tokens, every layer.
            A padding check compares a batch of one with the padded batch on six prompts.

Stages. Each readout row carries the tag in brackets in its "exp" field:

  patch [3]      donor patches: the donor's activations replace the recipient's at the horizon's tokens, at one
                 layer. A self-patch must change nothing (gate). `mirror` at every layer; then three layers are
                 chosen on the selection half (the first with the largest flip share, the last within 90% of it,
                 and one with about half of it); then the other donors, and patches of the last token or the number
                 tokens only, on a grid of layers (--layer-step) that includes the chosen ones; then partial
                 patches (x = 0.25, 0.5, 0.75) at the chosen layer. Later stages read the chosen layers from
                 meta.json if this stage is not run with them.
  generate       real generation under the patches at the chosen layers (and --extra-gen-layers), and of the mirror
                 donor prompts themselves.
  choice [5]     a fitted choice direction added from the last prompt token on. Needs --directions.
  pilot [7]      fitted horizon directions added at the horizon's tokens; the mean difference between the +0.2 and
                 -0.2 donors' activations as a direction; 19 random directions. Needs --directions.
  sweep [8]      a fine strength sweep of the fitted directions at the last horizon token, with 19 random
                 directions. Needs --directions. Layers: --site-layers.
  centroids [--tag, default 9]
                 every prompt is rewritten to each target horizon and the activation at the last horizon token is
                 captured (rewrites.jsonl; readout rows "text"). The centroid of a target is the mean of those
                 activations over the selection half (centroids.npz; steer/centroids.py). With --centroid-split
                 extraction the centroids come instead from the bank's extraction prompts, rewritten to the same
                 targets (centroid_prompts.jsonl): no item contributes to the vectors it is edited with, and all
                 items can be scored. --centroid-bank reads that split from another bank directory. A prompt
                 with the same text as an item apart from the horizon is left out. Arms, all at the last
                 horizon token, x = the target:
                   own      the prompt's own activation under the rewrite (a patch from the rewritten prompt)
                   replace  the centroid, in place of the activation
                   moveto   the activation plus (centroid - the curve at the prompt's own horizon)
                   sub4     the centroid's coordinates in the centroids' top 4 principal directions only
                 and, x = a shift in decades: `curve` (along the curve from the prompt's own horizon), `line` (the
                 same along the least-squares line), `shuffleNN` (curves with the centroids in random order).
                 A gate first checks that the per-prompt edits act as specified. Targets: 11 values of
                 log10(horizon / far delay) from -0.5 to 0.5, or with --absolute 25 values of log10(years) from
                 -0.2 to 2.2. --extra-arms adds leave-one-out centroids (loo, loo2), straight-line replacements
                 (fitline, chord, lineto), other subspace sizes (sub1, sub2, sub8) and a generation check of
                 `replace` on every prompt. --gen-check N runs that check on about N prompts instead, with the text
                 rewrites at the same targets, and records the agreement with the readout in the meta.
                 --controls LAYERS adds, for moveto: lineto_m (the line's direction with moveto's length,
                 prompt by prompt), randtoJ (random directions with that length), shuftoJ (shuffled curves);
                 and for replace: randrepJ (the same random directions with the length of replace's step,
                 |centroid - the prompt's own activation|, prompt by prompt), shufrepJ (replace by the shuffled
                 curves' centroid at the target); --n-controls of each (default 9). The mean step of replace and
                 of moveto per target is in the meta (replace_mean_norm_by_target, moveto_mean_norm_by_target).
                 --n-shuffles sets the number of shuffleNN curves (default 19).
                 With --directions, --controls also adds dirto_NAME for the fitted horizon directions (caa,
                 caa_near_only, probe, probe_adj at this layer): a step along the direction, towards the target,
                 with moveto's length prompt by prompt. A direction points to longer horizons as fitted.
                 --damage N measures, on about N prompts and at the rule layer, how far each edit leaves the
                 model's predictions after the edited token from those of the text rewrite to the same target
                 (damage.jsonl; steer/damage.py), for --damage-arms among the arms the run has.
                 Layers: --site-layers; the layer where `replace` follows the target best on the items' selection
                 half is recorded as rule_layer. That choice uses the items: to keep all items for scoring, give
                 one layer.
  chord [12]     interpolation between two horizons' activations: for three pairs of horizons, the patch at x in
                 0.1 .. 1.0 of the way from one rewrite's activations to the other's, against the text rewritten to
                 the same point; and how far the real midpoint's activation is from the chord's midpoint.

Files under --out: items.jsonl; generation.jsonl (rows {"arm", "layer", "replies"}); readout.jsonl (rows {"exp",
"arm", "layer", "x", "where", "y"}, y one per item in items.jsonl order, null where the item has no such donor);
rewrites[_TAG].jsonl and centroids[_TAG].npz; damage.jsonl (--damage); meta.json (--meta-out). Everything is flushed as it is written.

--directions is an .npz of vectors named "<site>/L<layer>/<name>" (sites prompt_end and horizon_last; names choice,
caa, caa_near_only, probe, probe_adj) with a .json beside it giving "typical_norm" per "<site>/L<layer>".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pbank.local_model import LocalChatModel, log
from pbank.provenance import utc_now
from pbank.records import read_jsonl
from steer import damage
from steer.centroids import Centroids, random_units
from steer.directions import random_directions
from steer.donors import DONORS, SHIFT, donor_horizon
from steer.edits import LinearEdit, PatchEdit, RowEdit
from steer.hooks import at_prompt
from steer.items import HIGH_RETURN, TEMPLATES, build_item, horizon_in_unit, horizon_span, l_of, locate_rewrite, render
from steer.layers import n_layers
from steer.provenance import code_commit
from steer.readout import Runner, as_list, far_share, from_prompt_end, read_openings, style_of, write_row

HERE = Path(__file__).resolve().parent
STAGES = ("patch", "generate", "choice", "pilot", "sweep", "centroids", "chord")
PATCH_ARMS = ("mirror", "same", "shiftp", "shiftm")
DAMAGE_ARMS = ("own", "replace", "moveto", "lineto_m", "fitline", "randto0", "shufto0",
               "dirto_caa", "dirto_caa_near_only", "dirto_probe", "dirto_probe_adj")
FITTED_ARMS = ("caa", "caa_near_only", "probe", "probe_adj")     # the horizon directions of fit_site_directions.py


class Session:
    """What every stage shares: the model, the items, the unedited readout, and the output files."""

    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.readout_path = self.out / "readout.jsonl"
        self.gen_path = self.out / "generation.jsonl"
        self.done = {(r["exp"], r["arm"], r["layer"], r["x"], r["where"]) for r in read_jsonl(self.readout_path)} \
            if self.readout_path.exists() else set()
        self.gens = {(r["arm"], r["layer"]): r for r in read_jsonl(self.gen_path)} if self.gen_path.exists() else {}
        self.lcm = LocalChatModel(args.model, allow_offload=args.allow_offload)
        self.run = Runner(self.lcm, args.batch)
        self.L = n_layers(self.lcm.model)
        self.layers = list(range(1, self.L))
        self.meta = {"started_utc": utc_now(), "code_commit": code_commit(), "model": self.lcm.describe(),
                     "args": {k: str(v) for k, v in vars(args).items()}, "n_layers": self.L, "shift": SHIFT}
        self.dirs = np.load(args.directions) if args.directions else None
        self.dmeta = json.loads(args.directions.with_suffix(".json").read_text()) if args.directions else None
        if self.dirs is not None:
            self.meta["directions_sha256"] = hashlib.sha256(args.directions.read_bytes()).hexdigest()
        log(f"{args.model}: {self.L} blocks; code {self.meta['code_commit']}")

    # -- preparation -------------------------------------------------------------------------------------------------

    def prepare_items(self) -> None:
        recs = [r for r in read_jsonl(self.args.bank / "prompts.jsonl") if r["split"] == self.args.split][:self.args.limit]
        if not recs:
            raise SystemExit(f"no {self.args.split} prompts in {self.args.bank}")
        try:
            self.items = [build_item(self.lcm.tok, self.run.chat_text, r, self.args.template, self.args.donor_fallback)
                          for r in recs]
        except ValueError as e:
            raise SystemExit(str(e))
        items = self.items
        self.N = len(items)
        self.all_n = list(range(self.N))
        counts = Counter(name for it in items for name in it["donors"])
        log(f"items: {self.N} {self.args.split} prompts; donors with the same token count: {dict(counts)}; "
            f"horizon tokens per prompt {dict(sorted(Counter(len(it['token_indices']) for it in items).items()))}")
        with open(self.out / "items.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        self.high = [it["rstar"] >= HIGH_RETURN for it in items]
        self.sel = [it["selection_half"] for it in items]
        self.has = {name: [n for n in self.all_n if name in items[n]["donors"]] for name in DONORS}

    def prepare_base(self) -> None:
        """Unedited generation; the reply's opening and the label tokens."""
        a, run, N = self.args, self.run, self.N
        if ("unsteered", None) not in self.gens:
            self.save_generation("unsteered", None, run.generate(self.items, self.all_n, a.max_new, a.gen_batch))
        self.base = self.gens[("unsteered", None)]["replies"]
        try:
            run.openings, run.label_ids = read_openings(self.lcm.tok, self.items, self.base, a.min_opening_share)
        except ValueError as e:
            raise SystemExit(str(e))
        self.meta["openings"] = dict(run.openings)
        self.meta["label_ids"] = run.label_ids
        log(f"base: {sum(r['choice'] is not None for r in self.base)} of {N} parsed; "
            f"far {sum(r['choice'] == 'far' for r in self.base)}")

    def prepare_readout0(self) -> None:
        """Unedited y for the items and the donor prompts, and the activations at the horizon's tokens."""
        a, run, items, N, all_n = self.args, self.run, self.items, self.N, self.all_n
        horizon_tokens = lambda n: items[n]["token_indices"]
        self.y0, self.acts0 = run.readout(items, all_n, capture_of=horizon_tokens)
        self.save_text_row("0", "unsteered", 0.0, self.y0)
        if a.meta_out != "meta.json":          # a later process, perhaps on another machine: keep its own unedited readout
            self.save_text_row("0", "unsteered:" + Path(a.meta_out).stem, 0.0, self.y0)
        self.donor_acts, self.donor_y = {}, {}
        for name in DONORS:
            self.donor_y[name], self.donor_acts[name] = run.readout(
                items, self.has[name], text_of=lambda n, name=name: items[n]["donors"][name]["text"], capture_of=horizon_tokens)
            self.save_text_row("0", f"donor_prompt:{name}", 0.0, self.donor_y[name])
        self.donor_acts["self"] = self.acts0
        agree = [(self.y0[n] > 0) == (self.base[n]["choice"] == "far") for n in all_n if self.base[n]["choice"]]
        log(f"readout0: unsteered readout agrees with the generated choice on {sum(agree)} of {len(agree)}; "
            f"far share by readout {far_share(as_list(self.y0, N), [True] * N):.3f}; {run.rate()}")
        diffs = []
        for n in all_n[:6]:
            it = items[n]
            y1, _ = run.forward([it["text"]], style_of(it), [it["far_label"]], [it["labels"]])
            diffs.append(abs(y1[0] - self.y0[n]))
        log(f"padding check: |y(batch of 1) - y(padded batch)| on 6 prompts: max {max(diffs):.3f}, "
            f"values {[round(d, 3) for d in diffs]}")
        self.meta["padding_check_max_abs_diff"] = max(diffs)

    # -- rows --------------------------------------------------------------------------------------------------------

    def save_text_row(self, exp: str, arm: str, x: float, y: dict) -> None:
        """A readout row of unedited prompts (no layer, no site), unless it is already there."""
        key = (exp, arm, None, x, "")
        if key not in self.done:
            write_row(self.readout_path, {"exp": exp, "arm": arm, "layer": None, "x": x, "where": "", "y": as_list(y, self.N)})
            self.done.add(key)

    def run_arm(self, exp, arm, layer, x, where, which, make_edit, text_of=None):
        """Read out the items `which` under an edit and append the row; None if the row is already there."""
        key = (exp, arm, layer, x, where)
        if key in self.done:
            return None
        y = as_list(self.run.readout(self.items, which, text_of=text_of, make_edit=make_edit), self.N)
        write_row(self.readout_path, {"exp": exp, "arm": arm, "layer": layer, "x": x, "where": where, "y": y})
        self.done.add(key)
        return y

    def rows_of(self, exp: str) -> list[dict]:
        return [r for r in read_jsonl(self.readout_path) if r["exp"] == exp]

    def save_generation(self, arm: str, layer, g: dict) -> None:
        self.gens[(arm, layer)] = {"arm": arm, "layer": layer, "replies": as_list(g, self.N)}
        write_row(self.gen_path, self.gens[(arm, layer)])

    def generate_arm(self, arm: str, layer, which: list[int], make_edit, row: dict, text_of=None) -> dict:
        """Generate under an edit (or, with text_of, another text), save, and log how often the generated choice has
        the sign of readout row `row`."""
        g = self.run.generate(self.items, which, self.args.max_new, self.args.gen_batch, make_edit=make_edit, text_of=text_of)
        self.save_generation(arm, layer, g)
        both = [n for n in which if g[n]["choice"]]
        same = sum((row["y"][n] > 0) == (g[n]["choice"] == "far") for n in both)
        log(f"generation {arm} at layer {layer}: parsed {len(both)} of {len(which)}; generated choice equals the "
            f"readout's sign on {same} of {len(both)}; far share generated "
            f"{np.mean([g[n]['choice'] == 'far' for n in both]):.3f}")
        return g

    def generation_agreement(self, arm: str, layer, row: dict, which: list[int]) -> dict:
        """For a saved generation, among the items `which`: prompts generated, replies with a parsed choice, and
        how many of those choose the side readout row `row` has."""
        replies = self.gens[(arm, layer)]["replies"]
        ran = [n for n in which if replies[n] is not None]
        parsed = [n for n in ran if replies[n]["choice"]]
        return {"n": len(ran), "parsed": len(parsed),
                "agree": sum((row["y"][n] > 0) == (replies[n]["choice"] == "far") for n in parsed)}

    def write_meta(self) -> None:
        (self.out / self.args.meta_out).write_text(json.dumps(self.meta, indent=1) + "\n")

    # -- edits -------------------------------------------------------------------------------------------------------

    def patch(self, name: str, layer: int, tokens: str = "all", x: float = 1.0):
        """A donor patch at the horizon's tokens: all of them, the last (the unit), or the number (all but the last)."""
        def make(ns):
            rows = []
            for n in ns:
                idx = self.items[n]["token_indices"]
                keep = list(range(len(idx))) if tokens == "all" else [len(idx) - 1] if tokens == "last" else list(range(len(idx) - 1))
                rows.append({"token_indices": [idx[k] for k in keep], "donor": self.donor_acts[name][n][layer, keep]})
            return {"edit": PatchEdit(), "x": x, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]),
                    "rows": rows}
        return make

    def at_last(self, edit, layer: int, vecs):
        """`edit` (PatchEdit or RowEdit) at each prompt's last horizon token, with vecs[n] ([d]) as item n's vector.
        vecs: [N, d], or [d] for the same vector for every prompt."""
        vecs = np.asarray(vecs)
        if vecs.ndim == 1:
            vecs = np.broadcast_to(vecs, (self.N, len(vecs)))

        def make(ns):
            rows = []
            for n in ns:
                v = torch.from_numpy(np.asarray(vecs[n], dtype=np.float32))
                rows.append({"token_indices": self.items[n]["token_indices"][-1:], **({"donor": v[None]} if edit.kind == "patch" else {"vec": v})})
            return {"edit": edit, "x": 1.0, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]), "rows": rows}
        return make

    def horizon_positions(self, tokens: str):
        return lambda ns: at_prompt([self.items[n]["token_indices"] if tokens == "all" else self.items[n]["token_indices"][-1:]
                                     for n in ns])

    def linear(self, site: str, layer: int, name: str, positions_for):
        """x -> an edit adding x * typical norm along fitted direction `name`."""
        v = self.dirs[f"{site}/L{layer:02d}/{name}"].astype(np.float64)
        return self.along(LinearEdit(v / np.linalg.norm(v), self.dmeta[f"{site}/L{layer:02d}"]["typical_norm"]), layer, positions_for)

    @staticmethod
    def along(edit, layer: int, positions_for):
        return lambda x: (lambda ns: {"edit": edit, "x": x, "layer": layer, "positions": positions_for(ns), "rows": None})


def spread_pairs(items: list[dict], n: int) -> list[int]:
    """About n item indices: ceil(n / 2) whole pairs, evenly spaced over the pairs in the items' order."""
    pairs = list(dict.fromkeys(it["pair_id"] for it in items))
    pick = {pairs[int(q)] for q in np.linspace(0, len(pairs) - 1, min(len(pairs), math.ceil(n / 2))).round()}
    return [k for k, it in enumerate(items) if it["pair_id"] in pick]


# ---- stages --------------------------------------------------------------------------------------------------------

def stage_patch(S: Session) -> None:
    a, run, items, all_n, layers, L = S.args, S.run, S.items, S.all_n, S.layers, S.L
    for layer in (layers[0], layers[len(layers) // 2]):            # self-patch: must change nothing
        y = run.readout(items, all_n, make_edit=S.patch("self", layer))
        worst = max(abs(y[n] - S.y0[n]) for n in all_n)
        log(f"patch: self-patch at layer {layer}: max |change in y| {worst:.4f}")
        if worst > 0.5:        # 0 is expected; a bf16 step of the logits is about 0.125
            raise SystemExit("self-patch changed the readout: the patch or its positions are wrong")
    for layer in layers:
        y = S.run_arm("3", "mirror", layer, 1.0, "all", S.has["mirror"], S.patch("mirror", layer))
        if y is not None and (layer % 5 == 0 or layer == layers[-1]):
            log(f"  patch: mirror layer {layer}: far share by readout {far_share(y, S.high):.3f} on high-return; {run.rate()}")

    def flip_share(row, keep):
        """Among items in `keep` whose donor prompt itself reads the other way: share whose patched readout has
        the donor prompt's sign, and how many such items."""
        ok = [n for n in all_n if keep[n] and row["y"][n] is not None and (S.donor_y["mirror"][n] > 0) != (S.y0[n] > 0)]
        return float(np.mean([(row["y"][n] > 0) == (S.donor_y["mirror"][n] > 0) for n in ok])) if ok else float("nan"), len(ok)

    mirror = {r["layer"]: r for r in S.rows_of("3") if r["arm"] == "mirror" and r["where"] == "all"}
    keep_sel = [h and s for h, s in zip(S.high, S.sel)]
    prof = {layer: flip_share(mirror[layer], keep_sel)[0] for layer in layers}
    if all(math.isnan(v) for v in prof.values()):       # no prompt whose donor reads the other way (a smoke test)
        log("patch: NO selection-half item has a mirror donor that reads the other way; taking the middle layer")
        prof = {layer: (1.0 if layer == layers[len(layers) // 2] else 0.0) for layer in layers}
    best = max(prof.values())
    l_star = min(layer for layer in layers if prof[layer] == best)
    l_late = max(layer for layer in layers if prof[layer] >= 0.9 * best)
    later = [layer for layer in layers if layer > l_star]
    l_partial = min(later, key=lambda layer: abs(prof[layer] - 0.5 * best)) if later else l_star
    S.meta["exp3"] = {"selected_layer": l_star, "late_layer": l_late, "partial_layer": l_partial,
                      "selection_profile": prof, "n_selection_items": flip_share(mirror[l_star], keep_sel)[1]}
    log(f"patch: selected layer {l_star} (flip share {best:.3f} on the selection half, n={S.meta['exp3']['n_selection_items']}); "
        f"late edge of the 90% window {l_late}; partial layer {l_partial} ({prof[l_partial]:.3f})")
    log("patch: mirror profile, selection half: " + " ".join(f"{layer}:{prof[layer]:.2f}" for layer in layers))
    grid = sorted(set(range(a.layer_step, L, a.layer_step)) | {l_star, l_late, l_partial} | set(a.extra_gen_layers))
    for layer in grid:
        for name in ("same", "shiftp", "shiftm"):
            S.run_arm("3", name, layer, 1.0, "all", S.has[name], S.patch(name, layer))
        for tokens in ("last", "number"):
            S.run_arm("3", "mirror", layer, 1.0, tokens, S.has["mirror"], S.patch("mirror", layer, tokens))
    for xx in (0.25, 0.5, 0.75):                                   # partial patches at the selected layer
        S.run_arm("3", "mirror", l_star, xx, "all", S.has["mirror"], S.patch("mirror", l_star, x=xx))
    log(f"patch done; {run.rate()}")
    S.write_meta()


def stage_generate(S: Session, l_star: int, l_late: int, l_partial: int) -> None:
    a = S.args
    arms = [(name, l_star) for name in PATCH_ARMS]
    arms += [("mirror", layer) for layer in dict.fromkeys((l_partial, l_late)) if layer != l_star]
    arms += [(name, layer) for layer in a.extra_gen_layers for name in PATCH_ARMS if (name, layer) not in arms]
    for name, layer in arms:
        if (name, layer) in S.gens:
            continue
        row = next(r for r in S.rows_of("3") if r["arm"] == name and r["layer"] == layer and r["where"] == "all" and r["x"] == 1.0)
        S.generate_arm(name, layer, S.has[name], S.patch(name, layer), row)
    # the donor prompts themselves, generated: what the text does, for the mirror arm
    if ("donor_prompt:mirror", None) not in S.gens:
        g = S.run.generate(S.items, S.has["mirror"], a.max_new, a.gen_batch,
                           text_of=lambda n: S.items[n]["donors"]["mirror"]["text"])
        S.save_generation("donor_prompt:mirror", None, g)
    log(f"generate done; {S.run.rate()}")


def stage_choice(S: Session) -> None:
    for layer in [q for q in (20, 26, 32, 38, 44) if q < S.L]:
        arm = S.linear("prompt_end", layer, "choice", lambda ns: from_prompt_end)
        for s in (0.05, 0.1, 0.2, 0.4):
            for x in (s, -s):
                S.run_arm("5", "choice", layer, x, "prompt_end+", S.all_n, arm(x))
        log(f"  choice at layer {layer} done; {S.run.rate()}")


def stage_pilot(S: Session, l_star: int) -> None:
    a, items, all_n, dirs, dmeta = S.args, S.items, S.all_n, S.dirs, S.dmeta
    pilot_layers = a.pilot_layers or list(dict.fromkeys(q for q in (l_star, max(1, l_star - 6)) if q < S.L))
    for layer in pilot_layers:
        for name in ("caa", "probe", "probe_adj"):
            for tokens in ("last", "all"):
                arm = S.linear("horizon_last", layer, name, S.horizon_positions(tokens))
                for s in (0.1, 0.2, 0.4, 0.8):
                    for x in (s, -s):
                        S.run_arm("7", name, layer, x, tokens, all_n, arm(x))
        # matched-pair direction: the mean, over selection-half prompts, of (shift+ donor - shift- donor) / 2 at
        # the last horizon token: what a +0.2 decade change of the horizon does there, on average. x = 1 adds it.
        pairs = [n for n in all_n if S.sel[n] and "shiftp" in items[n]["donors"] and "shiftm" in items[n]["donors"]]
        last = lambda name, n: S.donor_acts[name][n][layer, len(items[n]["token_indices"]) - 1].float()
        v = torch.stack([(last("shiftp", n) - last("shiftm", n)) / 2 for n in pairs]).mean(0).numpy()
        size = float(np.linalg.norm(v))
        typical = dmeta[f"horizon_last/L{layer:02d}"]["typical_norm"]
        cos = {name: float(v @ dirs[f"horizon_last/L{layer:02d}/{name}"] / size) for name in ("caa", "probe", "probe_adj", "choice")}
        S.meta.setdefault("exp7", {})[f"pair_diff_L{layer}"] = {"n_pairs": len(pairs), "norm": size, "typical_norm": typical,
                                                                "cosine_with": cos}
        log(f"  pilot layer {layer}: matched-pair direction from {len(pairs)} prompts, norm {size:.2f} "
            f"(typical norm {typical:.1f}); cosines {cos}")
        for tokens in ("last", "all"):
            arm = S.along(LinearEdit(v / size, size), layer, S.horizon_positions(tokens))
            for s in (0.5, 1.0, 2.0, 4.0):
                for x in (s, -s):
                    S.run_arm("7", "pair_diff", layer, x, tokens, all_n, arm(x))
        log(f"  pilot: fitted arms at layer {layer} done; {S.run.rate()}")
    # the fitted arm with the largest effect on the selection half, and 19 random directions of its size there
    keep_sel = [h and s for h, s in zip(S.high, S.sel)]
    rows7 = [r for r in S.rows_of("7") if r["arm"] in ("caa", "probe", "probe_adj")]
    effect = {}
    for r in rows7:
        if r["x"] > 0:
            minus = next(q for q in rows7 if (q["arm"], q["layer"], q["where"], q["x"]) == (r["arm"], r["layer"], r["where"], -r["x"]))
            effect[(r["arm"], r["layer"], r["where"], r["x"])] = far_share(r["y"], keep_sel) - far_share(minus["y"], keep_sel)
    (name, layer, tokens, s), e = max(effect.items(), key=lambda kv: abs(kv[1]))
    S.meta["exp7"]["largest_fitted_effect"] = {"arm": name, "layer": layer, "where": tokens, "x": s, "far_share_plus_minus_minus": e}
    log(f"pilot: largest fitted effect on the selection half: {name} layer {layer} at {tokens} tokens, x {s}: "
        f"far share(+x) - far share(-x) = {e:+.3f}; 19 random directions there")
    d = dirs[f"horizon_last/L{layer:02d}/{name}"].shape[0]
    for k, v in enumerate(random_directions(d, 19, seed=20261127)):
        arm = S.along(LinearEdit(v, dmeta[f"horizon_last/L{layer:02d}"]["typical_norm"]), layer, S.horizon_positions(tokens))
        for x in (s, -s):
            S.run_arm("7", f"random{k:02d}", layer, x, tokens, all_n, arm(x))
    log(f"pilot done; {S.run.rate()}")


def stage_sweep(S: Session) -> None:
    at_last_token = S.horizon_positions("last")
    for layer in S.args.site_layers:
        for name in ("caa", "caa_near_only", "probe", "probe_adj", "choice"):
            arm = S.linear("horizon_last", layer, name, at_last_token)
            for s in (0.0125, 0.025, 0.05, 0.075, 0.1, 0.15):
                for x in (s, -s):
                    S.run_arm("8", name, layer, x, "last", S.all_n, arm(x))
        log(f"  sweep: fitted arms at layer {layer} done; {S.run.rate()}")
        d = S.dirs[f"horizon_last/L{layer:02d}/caa"].shape[0]
        for k, v in enumerate(random_directions(d, 19, seed=20261129)):
            arm = S.along(LinearEdit(v, S.dmeta[f"horizon_last/L{layer:02d}"]["typical_norm"]), layer, at_last_token)
            for s in (0.05, 0.1):
                for x in (s, -s):
                    S.run_arm("8", f"random{k:02d}", layer, x, "last", S.all_n, arm(x))
        log(f"  sweep: random arms at layer {layer} done; {S.run.rate()}")


def stage_centroids(S: Session) -> None:
    a, run, items, N, all_n = S.args, S.run, S.items, S.N, S.all_n
    E = a.tag
    sfx = "" if E == "9" else f"_{E}"
    absolute = a.absolute
    targets = [round(-0.2 + 0.1 * k, 1) for k in range(25)] if absolute else [round(-0.5 + 0.1 * k, 1) for k in range(11)]
    if a.drop_zero:
        targets = [t for t in targets if t != 0.0]
    lay = list(a.site_layers)

    # every prompt rewritten to every target; its readout and its activation at the last horizon token
    rew = [[None] * N for _ in targets]            # rew[k][n] = {"text", "horizon", "l", "last"}
    with open(S.out / f"rewrites{sfx}.jsonl", "w") as f:
        for k, t in enumerate(targets):
            for n, it in enumerate(items):
                h = horizon_in_unit(it, (1.0 if absolute else it['d_far']) * 10 ** t)
                text, idx, decoded = locate_rewrite(S.lcm.tok, run.chat_text, it, h)
                if decoded.strip() != h:
                    raise SystemExit(f"{it['uid']}: rewrite tokens decode to {decoded!r}, not {h!r}")
                rew[k][n] = {"text": text, "horizon": h, "l": l_of(it, h), "last": idx[-1]}
                f.write(json.dumps({"uid": it["uid"], "target": t, "horizon": h, "l": rew[k][n]["l"]}) + "\n")
    worst = max(abs(rew[k][n]["l"] - (t - math.log10(items[n]["d_far"]) if absolute else t)) for k, t in enumerate(targets) for n in all_n)
    log(f"centroids: {len(targets)} targets x {N} prompts rewritten; largest |l of the rewrite - target| {worst:.4f}")
    acts9 = torch.zeros(len(targets), N, len(lay), S.acts0[0].shape[-1])
    for k, t in enumerate(targets):
        ys, acts = run.readout(items, all_n, text_of=lambda n, k=k: rew[k][n]["text"], capture_of=lambda n, k=k: [rew[k][n]["last"]])
        for n in all_n:
            acts9[k, n] = acts[n][lay, 0].float()
        S.save_text_row(E, "text", t, ys)
    log(f"centroids: rewrites read and captured; {run.rate()}")

    tt = np.array(targets)
    if a.centroid_split == "selection":        # the centroid prompts: the selection half of the items themselves
        source = acts9[:, [n for n in all_n if S.sel[n]]]
    else:                                      # or another split of the bank, which shares no prompt with the items
        source = other_split_activations(S, targets, lay)
    # a prompt's own place on the target axis: l, or (absolute targets) log10 of its horizon in years
    own_l = np.clip(np.array([it["l"] + math.log10(it["d_far"]) if absolute else it["l"] for it in items]), targets[0], targets[-1])
    d_log = np.array([math.log10(it["d_far"]) for it in items])
    EK = f"exp{E}"
    meta = S.meta[EK] = {"targets": targets, "layers": lay, "n_centroid_prompts": source.shape[1], "max_rewrite_l_error": worst,
                         "absolute": absolute, "tag": E, "centroid_split": a.centroid_split,
                         "n_controls": a.n_controls, "n_shuffles": a.n_shuffles, **getattr(S, "centroid_source", {})}
    np.savez(S.out / f"centroids{sfx}.npz", targets=tt,
             **{f"L{layer:02d}": source[:, :, li].mean(1).numpy() for li, layer in enumerate(lay)})

    def centroids(li: int) -> Centroids:
        """The mean over the centroid prompts, taken in float32 (as centroids.npz stores it)."""
        return Centroids(tt, source[:, :, li].mean(1).double().numpy())

    patch, add = PatchEdit(), RowEdit("add")

    # gate: adding (rewrite's activation - own activation) must equal replacing by the rewrite's activation,
    # and a subspace replacement by the prompt's own activation must change nothing
    layer0 = lay[0]
    own_act = np.stack([S.acts0[n][layer0, len(items[n]["token_indices"]) - 1].float().numpy() for n in all_n])
    first = acts9[0, :, 0].numpy()
    y_rep = run.readout(items, all_n, make_edit=S.at_last(patch, layer0, first))
    y_add = run.readout(items, all_n, make_edit=S.at_last(add, layer0, first - own_act))
    Bq = torch.linalg.qr(torch.randn(acts9.shape[-1], 4, generator=torch.Generator().manual_seed(0))).Q.T.contiguous()
    y_sub = run.readout(items, all_n, make_edit=S.at_last(RowEdit("subspace", Bq), layer0, own_act))
    g1 = max(abs(y_rep[n] - y_add[n]) for n in all_n)
    g2 = max(abs(y_sub[n] - S.y0[n]) for n in all_n)
    log(f"centroids: gate at layer {layer0}: max |replace - add of the difference| {g1:.4f}; "
        f"max |own-subspace replace - unsteered| {g2:.4f}")
    meta["gate"] = {"replace_vs_add": g1, "own_subspace_vs_unsteered": g2}
    if g1 > 0.5 or g2 > 0.5:
        raise SystemExit("centroids: gate failed: the per-prompt edits do not act as specified")

    shifts = (0.1, -0.1, 0.2, -0.2, 0.3, -0.3)
    K = len(targets)
    follow_sel = {}
    edits = {}                                 # (arm, layer, target) -> its edit, for --damage
    for li, layer in enumerate(lay):
        c = centroids(li)
        beta = c.slope()
        b_norm = float(np.linalg.norm(beta))
        subspace = lambda n: RowEdit("subspace", torch.from_numpy(c.basis(n).astype(np.float32)))

        def arm(name, x, edit, vecs, layer=layer):
            make = S.at_last(edit, layer, vecs)
            if a.damage and name in a.damage_arms and x in targets:
                edits[(name, layer, x)] = make           # kept for the damage measures at the rule layer
            return S.run_arm(E, name, layer, x, "last", all_n, make)

        norms = {f"curve:{dl:+.1f}": float(np.linalg.norm(c.shift(own_l, dl), axis=1).mean()) for dl in shifts}
        norms.update({f"line:{dl:+.1f}": float((np.abs(c.clip(own_l + dl) - own_l) * b_norm).mean()) for dl in shifts})
        adjacent = np.linalg.norm(np.diff(c.points, axis=0), axis=1)
        m = meta[f"L{layer}"] = {
            "pc_variance_share": c.variance_share().tolist(), "beta_norm_per_decade": b_norm,
            "centroid_norm": float(np.linalg.norm(c.points, axis=1).mean()),
            "adjacent_centroid_distance": adjacent.tolist(), "mean_edit_norm": norms}
        log(f"  centroids layer {layer}: centroid norm {m['centroid_norm']:.1f}; variance on PCs "
            f"{[round(float(v), 3) for v in c.variance_share()[:4]]}; |beta| per decade {b_norm:.2f}; "
            f"adjacent centroid distances {[round(float(v), 2) for v in adjacent]}")
        # the size of each edit's step from the prompt's own activation at the edited token, mean over prompts
        own_acts = np.stack([S.acts0[n][layer, len(items[n]["token_indices"]) - 1].double().numpy() for n in all_n])
        m["replace_mean_norm_by_target"] = {t: float(np.linalg.norm(c.points[k][None] - own_acts, axis=1).mean())
                                            for k, t in enumerate(targets)}
        m["moveto_mean_norm_by_target"] = {t: float(np.linalg.norm(c.move(k, own_l), axis=1).mean())
                                           for k, t in enumerate(targets)}
        rep_mean = np.mean(list(m["replace_mean_norm_by_target"].values()))
        move_mean = np.mean(list(m["moveto_mean_norm_by_target"].values()))
        log(f"  centroids layer {layer}: mean step from the prompt's own activation, over prompts and targets: replace "
            f"{rep_mean:.1f}, moveto {move_mean:.1f} (ratio {rep_mean / move_mean:.2f}); by target, replace "
            f"{[round(v, 1) for v in m['replace_mean_norm_by_target'].values()]}")
        sub4 = subspace(4)
        for k, t in enumerate(targets):
            arm("own", t, patch, acts9[k, :, li].numpy())
            arm("replace", t, patch, c.points[k])
            arm("moveto", t, add, c.move(k, own_l))
            arm("sub4", t, sub4, c.points[k])
        if a.extra_arms:
            fit_line, chord = c.fitted_line(), c.chord()
            subs = {kk: subspace(kk) for kk in (1, 2, 8)}
            for k, t in enumerate(targets):
                if 1 <= k <= K - 2:             # the centroid at t left out: the midpoint of its neighbours
                    arm("loo", t, patch, c.leave_out(k))
                if 2 <= k <= K - 3:
                    arm("loo2", t, patch, c.leave_out(k, gap=2))
                arm("fitline", t, patch, fit_line[k])
                arm("chord", t, patch, chord[k])
                arm("lineto", t, add, c.line_step(t, own_l))
                for kk, edit in subs.items():
                    arm(f"sub{kk}", t, edit, c.points[k])
        if a.controls is not None and layer in a.controls:
            rng = np.random.default_rng(20261130)
            units = random_units(a.n_controls, c.points.shape[1], rng)
            shuffled = [c.shuffled(rng) for _ in range(a.n_controls)]
            sizes, shufrep_sizes = {}, {}
            for k, t in enumerate(targets):
                sizes[t] = float(np.abs(c.signed_move_length(k, own_l)).mean())
                arm("lineto_m", t, add, c.matched_line_step(k, own_l))
                rand = c.scaled(k, own_l, units)
                for j in range(a.n_controls):
                    arm(f"randto{j}", t, add, rand[j])
                    arm(f"shufto{j}", t, add, shuffled[j].move(k, own_l))
            assert all(abs(sizes[t] - m["moveto_mean_norm_by_target"][t]) < 1e-6 * max(1.0, sizes[t]) for t in targets)
            # the controls for replace: the same random directions with replace's step length, and replacing by
            # the shuffled curves' centroids (the same shuffles as shufto)
            for k, t in enumerate(targets):
                rand = c.scaled(k, own_l, units, lengths=c.signed_replace_length(k, own_l, own_acts))
                for j in range(a.n_controls):
                    arm(f"randrep{j}", t, add, rand[j])
                    arm(f"shufrep{j}", t, patch, shuffled[j].points[k])
                shufrep_sizes[t] = float(np.mean([np.linalg.norm(cs.points[k][None] - own_acts, axis=1).mean()
                                                  for cs in shuffled]))
            m["shufrep_mean_norm_by_target"] = shufrep_sizes
            log(f"  centroids: replace's controls at layer {layer} done: mean step of randrepJ {rep_mean:.1f} (replace's, "
                f"except where the target is the prompt's own place), of shufrepJ {np.mean(list(shufrep_sizes.values())):.1f}; "
                f"{run.rate()}")
            fitted = {} if S.dirs is None else {name: S.dirs[key].astype(np.float64) for name in FITTED_ARMS
                                                if (key := f"horizon_last/L{layer:02d}/{name}") in S.dirs}
            if fitted:                      # fitted directions with moveto's length, towards the target
                units_f = np.stack([v / np.linalg.norm(v) for v in fitted.values()])
                m["fitted_direction_cosine_with_line"] = {name: float(u @ beta / b_norm) for name, u in zip(fitted, units_f)}
                for k, t in enumerate(targets):
                    steps = c.scaled(k, own_l, units_f)
                    for j, name in enumerate(fitted):
                        arm(f"dirto_{name}", t, add, steps[j])
                log(f"  centroids: fitted directions at layer {layer} done ({', '.join(fitted)}); cosines with the "
                    f"line {m['fitted_direction_cosine_with_line']}; {run.rate()}")
            m["lineto_mean_norm"] = float(np.mean([abs(t - own_l).mean() for t in targets]) * b_norm)
            log(f"  centroids: controls at layer {layer} done: mean curve displacement norm {np.mean(list(sizes.values())):.1f}, "
                f"mean least-squares line displacement norm {m['lineto_mean_norm']:.1f}; {run.rate()}")
        if a.extra_arms:
            m["line_residual_share"] = float(((c.points - fit_line) ** 2).sum() / ((c.points - c.points.mean(0)) ** 2).sum())
            m["loo_error_over_step"] = [float(np.linalg.norm(c.leave_out(k) - c.points[k]) /
                                              (0.5 * np.linalg.norm(c.points[k + 1] - c.points[k - 1]))) for k in range(1, K - 1)]
            log(f"  centroids: extra arms at layer {layer} done; share of centroid variance off the fitted line "
                f"{m['line_residual_share']:.3f}; {run.rate()}")
        for dl in shifts:
            arm("curve", dl, add, c.shift(own_l, dl))
            arm("line", dl, add, c.line_step(own_l + dl, own_l))
        rng = np.random.default_rng(20261129)
        for k in range(a.n_shuffles):
            cp = c.shuffled(rng)
            for dl in (0.2, -0.2):
                arm(f"shuffle{k:02d}", dl, add, cp.shift(own_l, dl))
        rows9 = [r for r in S.rows_of(E) if r["arm"] == "replace" and r["layer"] == layer]
        keep = [n for n in all_n if S.sel[n] and S.high[n]]
        eff = lambda r, n: r["x"] - d_log[n] if absolute else r["x"]          # the target as a multiple of the far delay
        follow_sel[layer] = float(np.mean([(r["y"][n] > 0) == (eff(r, n) > 0) for r in rows9 for n in keep if abs(eff(r, n)) >= 0.2]))
        log(f"  centroids layer {layer} done: replace follows the target on {follow_sel[layer]:.3f} of the selection half; {run.rate()}")

    l9 = max(lay, key=lambda q: follow_sel[q])
    meta["replace_follow_selection_half"] = follow_sel
    meta["rule_layer"] = l9
    c = centroids(lay.index(l9))
    row_of = lambda name, x: next(r for r in S.rows_of(E) if r["arm"] == name and r["layer"] == l9 and r["x"] == x)
    if a.extra_arms or a.gen_check:           # generation check of the centroid replacement at the rule layer
        # with --gen-check: on whole pairs spread over the items, and of the text rewrites too
        gen_n = spread_pairs(items, a.gen_check) if a.gen_check else all_n
        check = meta["generation_check"] = {"prompts": [items[n]["uid"] for n in gen_n], "arms": {}}
        for t in [q for q in (0.4, 0.8, 1.2, 1.6, 2.0) if q in targets] or targets[1::3]:
            k = targets.index(t)
            name = f"{E}:replace:{t:+.1f}"
            if (name, l9) not in S.gens:
                S.generate_arm(name, l9, gen_n, S.at_last(patch, l9, c.points[k]), row_of("replace", t))
            check["arms"][name] = S.generation_agreement(name, l9, row_of("replace", t), gen_n)
            if a.gen_check:
                name, row = f"{E}:text:{t:+.1f}", next(r for r in S.rows_of(E) if r["arm"] == "text" and r["x"] == t)
                if (name, None) not in S.gens:
                    S.generate_arm(name, None, gen_n, None, row, text_of=lambda n, k=k: rew[k][n]["text"])
                check["arms"][name] = S.generation_agreement(name, None, row, gen_n)
        if a.gen_check:
            check["arms"]["unsteered"] = S.generation_agreement("unsteered", None, {"y": as_list(S.y0, N)}, gen_n)
        tot = {key: sum(v[key] for v in check["arms"].values()) for key in ("n", "parsed", "agree")}
        check["all_arms"] = tot
        log(f"centroids: generation check on {len(gen_n)} prompts, {len(check['arms'])} arms: generated choice equals the "
            f"readout's sign on {tot['agree']} of {tot['parsed']} parsed replies ({tot['n']} generated)")
    if a.damage:
        measure_damage(S, E, l9, targets, rew, edits, meta)
    for kind in ("curve", "line") if E == "9" else ():
        for dl in (0.2, -0.2):
            if (f"9:{kind}:{dl:+.1f}", l9) not in S.gens:
                vecs = c.shift(own_l, dl) if kind == "curve" else c.line_step(own_l + dl, own_l)
                S.generate_arm(f"9:{kind}:{dl:+.1f}", l9, all_n, S.at_last(add, l9, vecs), row_of(kind, dl))
    log(f"centroids done; {run.rate()}")


def measure_damage(S: Session, E: str, layer: int, targets: list[float], rew: list, edits: dict, meta: dict) -> None:
    """The damage measures (steer/damage.py) of the arms in `edits` at `layer`, on about --damage prompts and every
    target: rows in damage.jsonl like the readout's, {"exp", "arm", "layer", "where", "x"} and one list per measure
    in items order, null for prompts not measured or whose rewrite has other tokens after the horizon."""
    a, run, items = S.args, S.run, S.items
    path = S.out / "damage.jsonl"
    arms = sorted({name for name, q, _ in edits if q == layer})
    have = {(r["exp"], r["arm"], r["layer"], r["x"]) for r in read_jsonl(path)}
    todo = [(name, t) for name in arms for t in targets if (E, name, layer, t) not in have]
    which = spread_pairs(items, a.damage)
    if not todo:
        log(f"centroids: damage rows of {len(arms)} arms already in {path.name}")
        return
    todo_arms = sorted({name for name, _ in todo})
    vals = {key: {m: {} for m in damage.KEYS} for key in todo}
    unaligned = 0
    last = lambda n: items[n]["token_indices"][-1]
    for style, ns in run.batches(items, which, a.damage_batch):
        labels = list(run.label_ids[style].values())
        none, tail_none = run.logprobs_from([items[n]["text"] for n in ns], style, [last(n) for n in ns])
        for k, t in enumerate(targets):
            if not any(q == t for _, q in todo):
                continue
            text, tail_text = run.logprobs_from([rew[k][n]["text"] for n in ns], style, [rew[k][n]["last"] for n in ns])
            ok = [damage.same_tail(x, y) for x, y in zip(tail_none, tail_text)]
            unaligned += len(ok) - sum(ok)
            for name in todo_arms:
                if (name, t) not in vals:
                    continue
                edit, _ = run.logprobs_from([items[n]["text"] for n in ns], style, [last(n) for n in ns], **edits[(name, layer, t)](ns))
                for i, n in enumerate(ns):
                    if ok[i]:
                        for m, v in damage.scalars(none[i], text[i], edit[i], labels).items():
                            vals[(name, t)][m][n] = v
                del edit
            del text
        del none
        log(f"  damage: {len(vals[todo[0]]['kl_text'])} of {len(which)} prompts; {run.rate()}")
    for (name, t), v in vals.items():
        write_row(path, {"exp": E, "arm": name, "layer": layer, "where": "last", "x": t, **{m: as_list(v[m], S.N) for m in damage.KEYS}})
    summary = {}
    for name in todo_arms:
        get = lambda m: np.array([q for t in targets if (name, t) in vals for q in vals[(name, t)][m].values()], float)
        unit = float(np.median(get("kl_text_ref")))
        summary[name] = {"kl_text_median_over_ref_median": float(np.median(get("kl_text")) / unit),
                         "kl_text_p90_over_ref_median": float(np.quantile(get("kl_text"), 0.9) / unit),
                         "kl_unedited_mean": float(get("kl_unedited").mean()), "kl_text_ref_median": unit,
                         "unhealthy_share": float((get("health") < 0.95).mean()), "n": int(len(get("kl_text")))}
        log(f"  damage {name}: kl_text median {summary[name]['kl_text_median_over_ref_median']:.3f} and 90th percentile "
            f"{summary[name]['kl_text_p90_over_ref_median']:.3f} of the rewrite's own median change ({unit:.4f} nats); "
            f"health < 0.95 on {summary[name]['unhealthy_share']:.3f} of {summary[name]['n']}")
    meta["damage"] = {"layer": layer, "prompts": [items[n]["uid"] for n in which], "arms": summary,
                      "rewrites_with_other_tokens_after_the_horizon": unaligned}
    log(f"centroids: damage of {len(todo_arms)} arms on {len(which)} prompts x {len(targets)} targets written; "
        f"{unaligned} (prompt, target) rewrites left out, other tokens after the horizon; {run.rate()}")


def other_split_activations(S: Session, targets: list[float], lay: list[int]) -> torch.Tensor:
    """Activations at the last horizon token of the prompts of --centroid-split, each rewritten to each target:
    [targets, prompts, layers, d]. The prompts are the split's prompts that state a horizon (the first
    --centroid-prompts in bank order), in the run's wording. The horizon is rewritten in years with two decimals,
    as the items' rewrites are, whatever unit the prompt used."""
    a, run, tok = S.args, S.run, S.lcm.tok
    bank = a.centroid_bank or a.bank
    recs = [r for r in read_jsonl(bank / "prompts.jsonl") if r["split"] == a.centroid_split and r["horizon"] is not None]
    if not a.centroid_bank:                    # the items' own bank: its ids name the same prompts
        shared = {r["uid"] for r in recs} & {it["uid"] for it in S.items}
        if shared:
            raise SystemExit(f"centroids: {len(shared)} prompts of split {a.centroid_split!r} are among the items")
    # a prompt that differs from an item only in its horizon becomes, once rewritten, the item's own rewrite: left out
    without_horizon = lambda text, span: text[:span[0]] + "\0" + text[span[1]:]
    item_texts = {without_horizon(it["text"], it["span"]) for it in S.items}
    prompts, same_text = [], []
    for r in recs:
        text = render(r, a.template)
        span = list(horizon_span(text, r["horizon"], a.template))
        if without_horizon(text, span) in item_texts:
            same_text.append(r["uid"])
        else:
            prompts.append({"uid": r["uid"], "text": text, "span": span, "d_far": r["far"]["delay_years"]})
    prompts = prompts[:a.centroid_prompts]
    if not prompts:
        raise SystemExit(f"centroids: no prompt with a horizon in split {a.centroid_split!r} of {bank}")
    S.centroid_source = {"centroid_bank": str(bank), "centroid_prompts_left_out_same_text_as_an_item": same_text}
    log(f"centroids: {len(prompts)} prompts of split {a.centroid_split!r} of {bank}; {len(same_text)} left out, "
        f"the same text as an item apart from the horizon: {same_text[:5]}")
    out = None
    with open(S.out / f"centroid_prompts{'' if a.tag == '9' else '_' + a.tag}.jsonl", "w") as f:
        for k, t in enumerate(targets):
            texts, last = [], []
            for pr in prompts:
                h = f"{(1.0 if a.absolute else pr['d_far']) * 10 ** t:.2f} years"
                text, idx, decoded = locate_rewrite(tok, run.chat_text, pr, h)
                if decoded.strip() != h:
                    raise SystemExit(f"{pr['uid']}: rewrite tokens decode to {decoded!r}, not {h!r}")
                texts.append(text)
                last.append([idx[-1]])
                f.write(json.dumps({"uid": pr["uid"], "target": t, "horizon": h}) + "\n")
            for b in range(0, len(texts), a.batch):
                acts = run.activations(texts[b:b + a.batch], last[b:b + a.batch], lay)
                if out is None:
                    out = torch.zeros(len(targets), len(prompts), len(lay), acts.shape[-1])
                out[k, b:b + a.batch] = acts[:, :, 0]
    log(f"centroids: {len(prompts)} prompts of split {a.centroid_split!r} rewritten to {len(targets)} targets and captured; {run.rate()}")
    return out


def stage_chord(S: Session) -> None:
    a, run, items, all_n = S.args, S.run, S.items, S.all_n
    pairs = [(-0.1, 0.5), (-0.5, 0.1), (-0.3, 0.3)]
    xs = [round(0.1 * k, 1) for k in range(1, 11)]
    lay = [q for q in a.chord_layers if q < S.L]
    S.meta["exp12"] = {"pairs": pairs, "layers": lay, "x": xs, "curvature": {}}

    def rewrite(it, l_t):
        """The prompt with its horizon at l_t, the number written in 5 tokens: (text, token indices) or None."""
        h = donor_horizon(it["d_far"] * 10 ** l_t / it["unit_years"], 5, it["unit"])
        if h is None:
            return None
        text, idx, decoded = locate_rewrite(S.lcm.tok, run.chat_text, it, h)
        return (text, idx) if decoded.strip() == h else None

    def read(texts_idx: dict, capture_it: bool):
        """texts_idx {n: (text, idx)} -> y {n}, acts {n: [len(lay), tokens, d]} (empty unless capture_it)."""
        which, text_of = sorted(texts_idx), lambda n: texts_idx[n][0]
        if not capture_it:
            return run.readout(items, which, text_of=text_of), {}
        ys, acts = run.readout(items, which, text_of=text_of, capture_of=lambda n: texts_idx[n][1])
        return ys, {n: acts[n][lay, :len(texts_idx[n][1])].clone() for n in which}

    for la, lb in pairs:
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
        S.meta["exp12"]["curvature"][name] = curv
        log(f"chord {name}: {len(ok)} prompts with both ends in the same tokens ({len(okm)} with the midpoint too); "
            f"midpoint off the chord (share of chord length), last token: " + " ".join(f"L{q}:{curv[q]['last_token']:.2f}" for q in lay))
        S.save_text_row("12", f"text:{name}", 0.0, yA)
        S.save_text_row("12", f"text:{name}", 1.0, yB)
        for x in xs[:-1]:
            if ("12", f"text:{name}", None, x, "") not in S.done:
                T = {n: r for n in ok if (r := rewrite(items[n], la + x * (lb - la))) is not None}
                S.save_text_row("12", f"text:{name}", x, read(T, False)[0])
        for li, layer in enumerate(lay):
            for x in xs:
                def make(ns, li=li, layer=layer, x=x):
                    rows = [{"token_indices": A[n][1], "donor": aB[n][li]} for n in ns]
                    return {"edit": PatchEdit(), "x": x, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]), "rows": rows}
                S.run_arm("12", f"chord:{name}", layer, x, "all", ok, make, text_of=lambda n: A[n][0])
        log(f"chord {name} done; {run.rate()}")


# ---- main ----------------------------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--bank", type=Path, default=HERE.parent / "prompt_bank" / "data" / "t0_s0",
                   help="bank directory; its --split prompts are used")
    p.add_argument("--split", default="verification",
                   help="the bank split used as items: verification (T0 banks) or transfer (prompt_bank/data/evaltype)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", nargs="+", choices=STAGES, default=["patch", "generate"])
    p.add_argument("--directions", type=Path,
                   help="fitted directions (.npz, with a .json beside it): stages choice, pilot, sweep; and the "
                        "dirto arms of centroids --controls")
    p.add_argument("--batch", type=int, default=50, help="prompts per readout pass")
    p.add_argument("--gen-batch", type=int, default=32)
    p.add_argument("--max-new", type=int, default=80)
    p.add_argument("--limit", type=int, help="only the first N --split prompts (smoke tests)")
    p.add_argument("--template", choices=TEMPLATES, default="bank", help="the wording the prompts are rendered in")
    p.add_argument("--donor-fallback", action="store_true",
                   help="try 1 to 3 decimals for a donor horizon (tokenizers without one token per digit)")
    p.add_argument("--min-opening-share", type=float, default=0.9,
                   help="refuse to read out unless one opening is written in this share of a label style's replies")
    p.add_argument("--allow-offload", action="store_true")
    p.add_argument("--meta-out", default="meta.json", help="file name under --out for this process's meta")
    p.add_argument("--layer-step", type=int, default=4, help="patch: grid of layers for the arms other than mirror")
    p.add_argument("--extra-gen-layers", type=int, nargs="+", default=[],
                   help="patch, generate: also run and generate the mirror, same and shift patches at these layers")
    p.add_argument("--pilot-layers", type=int, nargs="+",
                   help="pilot: the layers to try (default: the patch stage's chosen layer and the one 6 below it)")
    p.add_argument("--site-layers", type=int, nargs="+", default=[20, 26], help="sweep, centroids: the layers edited")
    p.add_argument("--chord-layers", type=int, nargs="+", default=[1, 8, 13, 16, 20, 24, 26, 28])
    p.add_argument("--tag", default="9", help="centroids: the rows' exp field, and the suffix of this stage's files")
    p.add_argument("--absolute", action="store_true",
                   help="centroids: targets are absolute horizons, log10(years) from -0.2 to 2.2, not multiples of the far delay")
    p.add_argument("--drop-zero", action="store_true", help="centroids: leave out the target 0 (horizon = far delay)")
    p.add_argument("--extra-arms", action="store_true", help="centroids: leave-one-out, straight-line and subspace arms")
    p.add_argument("--controls", type=int, nargs="*", help="centroids: the controls for moveto, at these layers")
    p.add_argument("--n-controls", type=int, default=9,
                   help="centroids: how many random directions and how many shuffled curves --controls runs")
    p.add_argument("--n-shuffles", type=int, default=19, help="centroids: how many shuffled curves the shift arms get")
    p.add_argument("--centroid-split", default="selection",
                   help="centroids: the prompts the centroids are averaged over: 'selection' (the selection half of "
                        "the items) or a split of the bank other than the items', e.g. extraction")
    p.add_argument("--gen-check", type=int,
                   help="centroids: generate `replace` and the text rewrites at five targets on about N prompts "
                        "(whole pairs spread over the items), and record how often the generated choice has the "
                        "readout's sign, with the unedited prompts'. Without it --extra-arms generates `replace` "
                        "on every prompt")
    p.add_argument("--damage", type=int,
                   help="centroids: measure the damage of the edits at the rule layer on about N prompts (whole "
                        "pairs spread over the items) and every target; writes damage.jsonl")
    p.add_argument("--damage-arms", nargs="+", default=list(DAMAGE_ARMS), help="centroids: the arms --damage measures")
    p.add_argument("--damage-batch", type=int, default=8,
                   help="centroids: prompts per damage pass (the logits of every position are held at once)")
    p.add_argument("--centroid-bank", type=Path,
                   help="centroids: the bank directory --centroid-split is read from (default: --bank). For a test "
                        "bank that has no split to spare; needs --centroid-split")
    p.add_argument("--centroid-prompts", type=int, help="centroids: only the first N prompts of --centroid-split")
    args = p.parse_args()
    needs_directions = [s for s in ("choice", "pilot", "sweep") if s in args.stages]
    if args.centroid_bank and args.centroid_split == "selection":
        p.error("--centroid-bank needs --centroid-split (the split of that bank to average over, e.g. extraction)")
    if needs_directions and not args.directions:
        p.error(f"--directions is required for {needs_directions}")

    S = Session(args)
    S.prepare_items()
    S.prepare_base()
    S.prepare_readout0()
    if "patch" in args.stages:
        stage_patch(S)
    elif (S.out / "meta.json").exists():           # the layers an earlier patch stage chose
        S.meta["exp3"] = json.loads((S.out / "meta.json").read_text()).get("exp3", {})
    chosen = S.meta.get("exp3", {})
    if not chosen and {"generate", "pilot"} & set(args.stages):
        raise SystemExit("generate and pilot need the layers chosen by the patch stage: run patch first, or with them")
    if "generate" in args.stages:
        stage_generate(S, chosen["selected_layer"], chosen["late_layer"], chosen["partial_layer"])
    if "choice" in args.stages:
        stage_choice(S)
    if "pilot" in args.stages:
        stage_pilot(S, chosen["selected_layer"])
    if "sweep" in args.stages:
        stage_sweep(S)
    if "centroids" in args.stages:
        stage_centroids(S)
    if "chord" in args.stages:
        stage_chord(S)
    S.meta["finished_utc"] = utc_now()
    S.meta["n_prompt_passes"] = S.run.n_passes
    S.write_meta()
    log(f"wrote {S.out}")


if __name__ == "__main__":
    main()
