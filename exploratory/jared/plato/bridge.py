"""The bridge (BridgeSpec.md): one model's horizon centroids, mapped by a Plato chat-anchor key, written by Alan's
centroid edit into another model, scored by Augusto's report card.

    python -m plato.bridge preflight --tokenizer DIR_OR_ID [DIR_OR_ID ...] --out OUT [--bank DIR --split transfer]
    python -m plato.bridge source --model DIR --out OUT/qwen --tag q8 [--layer 12]
    python -m plato.bridge anchors --model DIR --out FILE.npz [--layer L]
    python -m plato.bridge recipient --model DIR --out OUT/gemma --tag q8 --source-centroids OUT/qwen/centroids_q8.npz \
        --source-centroid-key L12 --source-anchors OUT/qwen/anchors_L12.npz [--layer 20] [--exp pk] [--nulls 19] \
        [--deadline UNIX] [--bank DIR --split transfer] [--reuse FORWARD_RUN/gemma]
    python -m plato.bridge score --run OUT/gemma --tag q8 [--exp pk] [--layer 20] [--m1 centroids_m1.npz] \
        [--source-run OUT/qwen --source-exp q8 --source-layer 12] [--preflight FILE ...] [--result FILE]

Steps (--layer defaults to round(n_layers / 3), the key depth: Qwen3-8B 12, Gemma 4 31B 20):
  preflight  tokenizer only: every prompt the centroid stage rewrites (the bank's items and the centroid bank's
             extraction prompts, at the 25 absolute targets) has its unit (" years" in T0 banks) as its last horizon
             token (§6). Writes OUT/preflight_<name>.json; exit 1 if any fails.
  source     Alan's steering/steer_horizon.py, stage `centroids`, unmodified, with the main run's bank flags and no
             controls (exp = --tag, one site layer: centroids_<tag>.npz, the model's own reference arms), and the
             model's chat anchors at that layer (anchors_L<layer>.npz).
  anchors    only the chat anchors at one layer, for a source whose centroids exist already (e.g. the main run's
             centroids_m1.npz for Gemma 4).
  recipient  the recipient's chat anchors at --layer (saved, so it can be a later run's source); the key
             plato.keys.choose(source, recipient, 1/3, "words") (key_<tag>.json, key_<tag>.npz); the source
             centroids mapped through it (mapped_<tag>.npz); the recipient's own centroid stage (exp --exp:
             replace, moveto, own, text, unedited are the reference arms; centroids_<exp>.npz); then, as readout rows
             of exp --exp at --layer, the last horizon token, x = the target:
               replace_<tag>   the mapped source centroid of the target, in place of the activation      primary
               moveto_<tag>    + (mapped curve at the target - mapped curve at the prompt's own horizon)  secondary
               shufmap<j>      replace by the mapped centroids with the targets permuted (seed j)         null 1
               shufkey<j>      replace by the source centroids mapped through the same kind of key fit on
                               shuffled anchor pairs (seed j)                                              null 2
             A run directory holds one source (the null names carry no tag). Rows are flushed as written and
             skipped when present (resume). No arm starts past --deadline (exit 3 then). If finishing the nulls at
             the rate of their first 10 minutes would pass the deadline, they drop to 9 per family (§7).
             bridge_<tag>.json records what was done.
             --bank/--split: the items (default t0_eval_s1 verification; an eval-type bank with --split transfer,
             BridgeEvalsSpec.md). --reuse DIR: the key, the mapped centroids and the recipient's anchors are read from
             an earlier recipient run (key_<tag>.json/.npz, mapped_<tag>.npz, anchors_L<layer>.npz) instead of fit
             again; the step stops unless the saved key maps the source centroids to exactly the saved mapped ones.
  score      report_card.py on the recipient's run (--subset all), with the two null families added at runtime:
             card_<exp>_<tag>_L<layer>.md/.json, and bridge_result.json with the pass rule (§5), the transfer share
             (bootstrap interval) and the validity checks (§6) that the files allow.

Layer L is the output of decoder block L (steering/steer/layers.py) in the centroids, the edits and the anchors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "prompt_bank"))
sys.path.insert(0, str(REPO / "experiments" / "steering"))
sys.path.append(str(REPO / "experiments" / "main_experiment"))     # appended: its damage.py must not shadow anything
import report_card  # noqa: E402
import steer_horizon  # noqa: E402
from pbank import local_model  # noqa: E402
from pbank.provenance import utc_now  # noqa: E402
from pbank.records import read_jsonl  # noqa: E402
from steer.centroids import Centroids  # noqa: E402
from steer.edits import PatchEdit, RowEdit  # noqa: E402
from steer.items import build_item, horizon_span, locate_rewrite, render  # noqa: E402
from steer.layers import n_layers  # noqa: E402

from plato import inputs  # noqa: E402
from plato import keys  # noqa: E402
from plato.extract import forward_states, label_pair  # noqa: E402
from plato.rotation import map_states  # noqa: E402

BANK = REPO / "experiments" / "prompt_bank" / "data" / "t0_eval_s1"
CENTROID_BANK = REPO / "experiments" / "prompt_bank" / "data" / "t0_s0"
TARGETS = [round(-0.2 + 0.1 * k, 1) for k in range(25)]       # steer_horizon.py --absolute: log10(years)
KEY_FRAC = 1 / 3          # the anchors' depth slot in keys.chat_pairs; the layer itself is stored beside it
K_SMALL = 9               # §7: nulls per family if the full 19 would not finish
RATE_WINDOW_S = 600       # §7: the null rate is measured over the first 10 minutes
MAIN_RUN_REPLACE = 0.905  # §1: main run m1, Gemma's own replace at layer 20
CENTROID_MATCH = 0.02     # §6 "to bf16 noise": largest per-target |ours - m1| / |m1| allowed (fixed before the run)
BRIDGE_NULLS = {"shuffled map": r"shufmap\d+", "shuffled key": r"shufkey\d+"}
RELOAD_TOL = 1e-9         # BridgeEvalsSpec.md §3: a reused key must give back its mapped centroids to rounding


# pbank's model_revision is documented to return None for a local directory, but huggingface_hub 1.x raises on a
# path instead. The box loads models from plato.fetch's directories, so Session would fail in describe(). This only
# changes the provenance field in Alan's meta, not any computation.
_hub_revision = local_model.model_revision


def _revision(model_id):
    return None if Path(model_id).is_dir() else _hub_revision(model_id)


local_model.model_revision = _revision


# ---- Alan's centroid stage ---------------------------------------------------------------------------------------

def alan_args(argv: list[str]) -> argparse.Namespace:
    """steer_horizon.main()'s own parser and checks applied to argv. main() builds its parser inside itself, so it is
    run up to the point where it would load the model (Session), and the parsed arguments are kept."""
    class Parsed(Exception):
        pass

    def keep(args):
        raise Parsed(args)

    real_session, real_argv = steer_horizon.Session, sys.argv
    steer_horizon.Session, sys.argv = keep, ["steer_horizon.py", *argv]
    try:
        steer_horizon.main()
    except Parsed as parsed:
        return parsed.args[0]
    finally:
        steer_horizon.Session, sys.argv = real_session, real_argv
    raise RuntimeError("steer_horizon.main() did not reach Session")


def alan_argv(model, out, exp, layer, extra=(), bank=BANK, split="verification") -> list[str]:
    """The main run's bank flags (BridgeSpec.md §2); centroids only, one layer, no controls, shuffles, generation
    check or damage (none of them changes the centroids or the reference arms). bank/split: the items."""
    return ["--model", str(model), "--bank", str(bank), "--split", split, "--centroid-bank", str(CENTROID_BANK),
            "--centroid-split", "extraction", "--out", str(out), "--stages", "centroids", "--site-layers", str(layer),
            "--tag", exp, "--absolute", "--n-shuffles", "0", "--meta-out", f"meta_exp{exp}.json", *extra]


def alan_session(model, out, exp, layer, extra=(), bank=BANK, split="verification"):
    """Alan's Session, prepared as main() prepares it (items, unedited generation, unedited readout)."""
    S = steer_horizon.Session(alan_args(alan_argv(model, out, exp, layer, extra, bank, split)))
    S.prepare_items()
    S.prepare_base()
    S.prepare_readout0()
    return S


def run_centroid_stage(S) -> None:
    steer_horizon.stage_centroids(S)
    S.meta["finished_utc"] = utc_now()
    S.meta["n_prompt_passes"] = S.run.n_passes
    S.write_meta()


def default_layer(model) -> int:
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model)
    return round(getattr(config, "text_config", config).num_hidden_layers / 3)


# ---- chat anchors and the key -------------------------------------------------------------------------------------

def extract_anchors(tok, model, layer: int, path: Path) -> dict:
    """plato.extract.run_chat at exactly one layer, stored with fracs = [KEY_FRAC] so that keys.choose(..., KEY_FRAC,
    ...) reads it. Kept if the file exists."""
    if not path.exists():
        rows = inputs.chat_anchor_rows()
        enc = [inputs.encode_chat_anchor(tok, r) for r in rows]
        a, b = label_pair(tok, "a")
        states, picked, _ = forward_states(model, [layer], [e["ids"] for e in enc], [e["keys"] for e in enc],
                                           [[a, b] for _ in enc], show="chat anchors")
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez(partial, states=states, fracs=np.array([KEY_FRAC]), positions=np.array(inputs.CHAT_POSITIONS),
                 ids=np.array([r["id"] for r in rows]), b_minus_a=picked[:, 1] - picked[:, 0], layer=layer,
                 n_layers=n_layers(model))
        os.replace(partial, path)
        print(f"chat anchors at layer {layer}: {states.shape} -> {path}", flush=True)
    return load_anchors(path)


def load_anchors(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_saved_key(run_dir: Path, tag: str, layer: int, points: np.ndarray) -> tuple[dict, np.ndarray]:
    """An earlier recipient run's key (key_<tag>.json/.npz) and its mapped centroids (mapped_<tag>.npz), for the same
    source centroids `points`. The saved mapped centroids are returned as they are: the edit writes the very vectors
    the earlier run wrote. The key was fit in float32 and saved as float32, so mapping `points` through it again gives
    them back up to the float64 product's rounding, which depends on the machine's BLAS (bit-equal on the laptop, not
    on the box); a reload further off than RELOAD_TOL (relative) means another key or other source centroids, and the
    step stops."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / f"key_{tag}.json").read_text())
    if meta["recipient_layer"] != layer:
        raise SystemExit(f"{run_dir}: key for layer {meta['recipient_layer']}, not {layer}")
    with np.load(run_dir / f"key_{tag}.npz") as z:
        key = {k: z[k].astype(np.float64) for k in z.files}
    with np.load(run_dir / f"mapped_{tag}.npz") as z:
        saved_source, saved_mapped = z["source"], z["mapped"]
    again = map_states(key, points)
    error = float(np.linalg.norm(again - saved_mapped) / np.linalg.norm(saved_mapped))
    print(f"bridge: reused key from {run_dir}; reload vs saved mapped centroids: relative error {error:.1e}, "
          f"bit-equal {np.array_equal(again, saved_mapped)}", flush=True)
    if not (np.array_equal(saved_source, points) and error <= RELOAD_TOL):
        raise SystemExit(f"{run_dir}: the saved key does not reproduce mapped_{tag}.npz from these source centroids "
                         f"(relative error {error:.1e})")
    return {"choice": meta["choice"], "table": meta["table"], "key": key, "reload_relative_error": error}, saved_mapped


def shuffled_order(n: int, seed: int) -> np.ndarray:
    """A permutation of n targets (seed), redrawn until it is not the identity."""
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(n)
        if (perm != np.arange(n)).any():
            return perm


def shuffled_anchor_key(choice: dict, za, zb, seed: int, device="cpu") -> dict:
    """The chosen kind of key (positions, map, ridge) fit on the train anchor pairs with the pairing shuffled, as
    plato.steer.choose_chat_key's draw_shuffled does."""
    return keys.fit(choice, za, zb[np.random.default_rng(seed).permutation(len(zb))], device)


def own_place(items: list[dict], targets) -> np.ndarray:
    """Each item's own horizon in log10(years), clamped to the targets (steer_horizon.stage_centroids, --absolute)."""
    return np.clip(np.array([it["l"] + math.log10(it["d_far"]) for it in items]), targets[0], targets[-1])


def reduced_k(k: int, next_j: int, seconds_per_pair: float, now: float, deadline: float) -> int:
    """§7: nulls per family drop to K_SMALL if running pairs next_j .. k-1 at the measured rate would pass the
    deadline (never below the pairs already started)."""
    if k > K_SMALL and now + (k - next_j) * seconds_per_pair > deadline:
        return max(K_SMALL, next_j)
    return k


def run_bridge_arms(S, exp: str, layer: int, tag: str, targets, mapped, null_key_mapped, k: int, deadline: float,
                    record: dict, save) -> bool:
    """The bridge's arms on Alan's Session S, in the spec's order: primary, secondary, then the nulls in pairs
    (shufmap j, shufkey j) so both families always have the same number of draws. null_key_mapped(j): the source
    centroids mapped through null key j, [targets, d]. Returns False if the deadline stopped it."""
    targets = [float(t) for t in targets]
    patch, add = PatchEdit(), RowEdit("add")
    curve = Centroids(targets, mapped)
    own = own_place(S.items, targets)

    def arm(name, edit, vectors):
        """vectors() -> per target, [d] (every item) or [items, d]; only called if the arm runs."""
        if all((exp, name, layer, t, "last") in S.done for t in targets):
            return "done"
        if time.time() > deadline:
            return "deadline"
        vecs = vectors()
        for i, t in enumerate(targets):
            S.run_arm(exp, name, layer, t, "last", S.all_n, S.at_last(edit, layer, vecs[i]))
        record["arms_run"].append({"arm": name, "utc": utc_now()})
        save(record)
        print(f"bridge: {name} done; {S.run.rate()}", flush=True)
        return "ran"

    for name, edit, vectors in ((f"replace_{tag}", patch, lambda: mapped),
                                (f"moveto_{tag}", add, lambda: [curve.move(i, own) for i in range(len(targets))])):
        if arm(name, edit, vectors) == "deadline":
            return False

    k = min(k, record.get("k_reduced_to", k))       # a resumed run keeps an earlier §7 reduction
    record["k_final"] = k
    seconds, pairs_run, decided = 0.0, 0, False
    j = 0
    while j < k:
        perm = shuffled_order(len(targets), j)
        record.setdefault("shufmap_permutations", {})[str(j)] = perm.tolist()
        started = time.time()
        results = [arm(f"shufmap{j}", patch, lambda: mapped[perm]),
                   arm(f"shufkey{j}", patch, lambda: null_key_mapped(j))]
        if "deadline" in results:
            return False
        if "ran" in results:
            seconds += time.time() - started
            pairs_run += 1
        j += 1
        if not decided and seconds >= RATE_WINDOW_S:
            decided = True
            new_k = reduced_k(k, j, seconds / pairs_run, time.time(), deadline)
            record["rate_check"] = {"seconds_per_pair": seconds / pairs_run, "pairs_measured": pairs_run,
                                    "k_before": k, "k_after": new_k, "utc": utc_now()}
            if new_k < k:
                print(f"bridge: nulls at {seconds / pairs_run:.0f} s per pair would pass the deadline: "
                      f"{k} -> {new_k} per family (BridgeSpec.md §7)", flush=True)
                record["k_reduced_to"] = new_k
            k = record["k_final"] = new_k
            save(record)
    return True


def compute_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---- steps -------------------------------------------------------------------------------------------------------

def run_source(model, out: Path, tag: str, layer: int, extra=()) -> None:
    S = alan_session(model, out, tag, layer, extra)
    extract_anchors(S.lcm.tok, S.lcm.model, layer, out / f"anchors_L{layer}.npz")
    run_centroid_stage(S)


def run_anchors(model, path: Path, layer: int | None) -> None:
    from plato.extract import load
    tok, lm = load(str(model), compute_device())
    extract_anchors(tok, lm, layer or round(n_layers(lm) / 3), path)


def run_recipient(model, out: Path, tag: str, source_centroids, source_key: str, source_anchors, layer: int,
                  exp: str = "pk", nulls: int = 19, deadline: float = math.inf, extra=(), bank=BANK,
                  split: str = "verification", reuse=None) -> bool:
    """Returns False if the deadline stopped it before every arm ran. reuse: an earlier recipient run directory whose
    key, mapped centroids and anchors are used as they are (load_saved_key)."""
    device = compute_device()
    with np.load(source_centroids) as z:
        targets, points = z["targets"], z[source_key].astype(np.float64)
    if [round(float(t), 1) for t in targets] != TARGETS:
        raise SystemExit(f"{source_centroids}: targets {targets} are not the 25 absolute targets")
    S = alan_session(model, out, exp, layer, extra, bank, split)
    out = Path(out)
    record_path = out / f"bridge_{tag}.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {
        "tag": tag, "exp": exp, "layer": layer, "model": str(model), "source_centroids": str(source_centroids),
        "source_centroid_key": source_key, "source_anchors": str(source_anchors), "bank": str(bank),
        "split": split, "reused_key_from": None if reuse is None else str(reuse),
        "started_utc": utc_now(), "arms_run": []}
    record["k_planned"] = nulls
    record["deadline"] = None if math.isinf(deadline) else deadline
    save = lambda r: record_path.write_text(json.dumps(r, indent=1) + "\n")

    # the key first: a failure here costs minutes, not the centroid stage
    src = {"chat": load_anchors(source_anchors)}
    if reuse is None:
        rec = {"chat": extract_anchors(S.lcm.tok, S.lcm.model, layer, out / f"anchors_L{layer}.npz")}
        chosen = keys.choose(src, rec, KEY_FRAC, "words", device)
        np.savez(out / f"key_{tag}.npz", **{k: np.asarray(v, np.float32) for k, v in chosen["key"].items()})
        mapped = map_states(chosen["key"], points)
    else:
        rec = {"chat": load_anchors(Path(reuse) / f"anchors_L{layer}.npz")}
        chosen, mapped = load_saved_key(reuse, tag, layer, points)
    (out / f"key_{tag}.json").write_text(json.dumps(
        {"choice": chosen["choice"], "table": chosen["table"], "frac": KEY_FRAC, "criterion": "words",
         "source_layer": int(src["chat"]["layer"]), "recipient_layer": layer,
         "reused_from": None if reuse is None else str(reuse),
         "reload_relative_error": chosen.get("reload_relative_error")}, indent=1) + "\n")
    np.savez(out / f"mapped_{tag}.npz", targets=targets, mapped=mapped, source=points)
    print(f"bridge: key {chosen['choice']}; mapped {len(targets)} centroids into {mapped.shape[1]} dims", flush=True)
    save(record)

    run_centroid_stage(S)                       # the reference arms, and the recipient's own centroids
    za, zb = keys.chat_pairs(src, rec, KEY_FRAC, keys.SUBSETS[chosen["choice"]["positions"]], train=True)
    null_mapped = lambda j: map_states(shuffled_anchor_key(chosen["choice"], za, zb, j, device), points)
    finished = run_bridge_arms(S, exp, layer, tag, targets, mapped, null_mapped, nulls, deadline, record, save)
    record["stopped_at_deadline"] = not finished
    record["finished_utc"] = utc_now()
    save(record)
    S.meta["n_prompt_passes"] = S.run.n_passes
    S.write_meta()
    return finished


# ---- preflight (tokenizer only) ---------------------------------------------------------------------------------

def preflight(tokenizer, out: Path, bank=BANK, split: str = "verification") -> bool:
    """§6: the unit is the last horizon token of every rewrite the centroid stage makes: the items (the bank's split,
    t0_eval_s1 verification by default, written as steer_horizon.stage_centroids writes them, in the item's unit:
    " years" in T0 banks) and every horizon prompt of the centroid bank's extraction split (a superset of the
    centroid prompts, rewritten in years), at every target. §8: the chat template renders the
    bank's prompts (one user turn, no system message: pbank's LocalChatModel.chat_text), and pbank knows the model's
    end-of-turn token (LocalChatModel refuses to load a model without one, so Alan's stage cannot run on it)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer))
    # exactly the model input LocalChatModel gives the stage (thinking off), without loading a model
    chat_text = lambda text: local_model.LocalChatModel.chat_text(SimpleNamespace(tok=tok), text, False)
    checked, failures, problems = 0, [], {}
    items = [r for r in read_jsonl(Path(bank) / "prompts.jsonl") if r["split"] == split]
    try:
        chat_text(items[0]["text"])
    except Exception as e:                      # a template error is a result here, not a crash
        problems["chat_template"] = f"{type(e).__name__}: {e}"
    try:
        local_model.single_token_id(tok, local_model.END_OF_TURN_TOKENS, "end-of-turn")
    except ValueError as e:
        problems["pbank_end_of_turn"] = str(e)

    def check(uid, prompt, unit):
        nonlocal checked
        for t in TARGETS:
            h = f"{10 ** t:.2f} {unit}"
            text, idx, decoded = locate_rewrite(tok, chat_text, prompt, h)
            ids = tok(chat_text(text), add_special_tokens=False)["input_ids"]
            last = tok.decode([ids[idx[-1]]])
            checked += 1
            if decoded.strip() != h or last.strip() != unit:
                failures.append({"uid": uid, "target": t, "decoded": decoded, "last_token": last})

    for r in items if "chat_template" not in problems else ():
        try:
            it = build_item(tok, chat_text, r)
        except ValueError as e:
            failures.append({"uid": r["uid"], "error": str(e)})
            continue
        check(it["uid"], it, it["unit"])
    extraction = [r for r in read_jsonl(CENTROID_BANK / "prompts.jsonl")
                  if r["split"] == "extraction" and r["horizon"] is not None]
    for r in extraction if "chat_template" not in problems else ():
        text = render(r, "bank")
        check(r["uid"], {"text": text, "span": list(horizon_span(text, r["horizon"], "bank"))}, "years")
    result = {"tokenizer": str(tokenizer), "bank": str(bank), "split": split, "n_items": len(items), "n_centroid_bank_prompts": len(extraction),
              "n_rewrites_checked": checked, "n_failures": len(failures), "failures": failures[:20],
              "chat_template_renders": "chat_template" not in problems,
              "pbank_end_of_turn_known": "pbank_end_of_turn" not in problems, "problems": problems,
              "ok": not failures and checked > 0 and not problems}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"preflight_{Path(str(tokenizer)).name}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"preflight {tokenizer}: {checked} rewrites, {len(failures)} failures; problems {problems}", flush=True)
    return result["ok"]


# ---- score -------------------------------------------------------------------------------------------------------

def card(run_dir, exp, layer, arms, comparators, B=2000) -> tuple[dict, object]:
    """report_card.score with the bridge's null families added to Augusto's, without editing his file."""
    run = report_card.Run(run_dir, exp, layer, subset="all")
    saved = report_card.NULL_FAMILIES
    report_card.NULL_FAMILIES = {**saved, **BRIDGE_NULLS}
    try:
        return report_card.score(run, arms, comparators, B=B), run
    finally:
        report_card.NULL_FAMILIES = saved


def stat(s) -> dict:
    return {"est": float(s.est), "lo": float(s.lo), "hi": float(s.hi), "n": int(s.n)}


def strength(share: float) -> str:
    return "strong" if share >= 0.5 else "partial" if share >= 0.2 else "weak"


def score(run_dir: Path, tag: str, exp: str, layer: int | None, result_path: Path, m1=None, source=None,
          preflights=(), B: int = 2000, inclusion_rule: bool = False) -> dict:
    """layer None: the recipient step's (bridge_<tag>.json). inclusion_rule (§8, the reverse run): the transfer is
    decided only if the recipient's own replace beats unedited with the 95% interval of the difference above 0."""
    run_dir = Path(run_dir)
    record_path = run_dir / f"bridge_{tag}.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    layer = record["layer"] if layer is None else layer
    primary, secondary = f"replace_{tag}", f"moveto_{tag}"
    out, run = card(run_dir, exp, layer, (primary, secondary, "replace", "moveto"), ("none", "own", "text"), B)
    stem = run_dir / f"card_{exp}_{tag}_L{layer}"
    stem.with_suffix(".md").write_text(report_card.to_markdown(out))
    stem.with_suffix(".json").write_text(report_card.to_json(out))
    k_final = record.get("k_final", record.get("k_planned", 19))

    # the transfer share, on the same bootstrap draws as the card (same pairs, seed and margin)
    S = report_card.Scorer(run, B, 0, 0.2)
    result = {"run": str(run_dir), "tag": tag, "exp": exp, "layer": layer, "k_planned": record.get("k_planned"),
              "k_final": k_final, "stopped_at_deadline": record.get("stopped_at_deadline"), "arms": {}}
    for arm, role in ((primary, "primary"), (secondary, "secondary")):
        if arm not in out["arms"]:
            result["arms"][arm] = {"role": role, "missing": True}
            continue
        ts = report_card.common(run, arm, "replace")
        fa, fr, fn = S.follows(arm, ts), S.follows("replace", ts), S.follows("none", ts)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = report_card.Stat.of((fa - fn) / (fr - fn))
        nulls = {fam: out["nulls"].get(f"{arm} vs {fam}") for fam in BRIDGE_NULLS}
        complete = all(n is not None and n["K"] >= k_final for n in nulls.values())
        above = {fam: bool(n is not None and n["arm"] > n["null_max"]) for fam, n in nulls.items()}
        minus_none = out["diffs"][f"{arm} - none"]["follows"]
        rule = {"above_every_null": above, "minus_unedited_ci_above_0": bool(minus_none.lo > 0),
                "nulls_complete": complete}
        transfers = all(above.values()) and rule["minus_unedited_ci_above_0"]
        result["arms"][arm] = {
            "role": role, "follows": stat(out["arms"][arm]["follows"]), "minus_unedited": stat(minus_none),
            "transfer_share": stat(share), "transfer_strength": strength(share.est),
            "nulls": {fam: None if n is None else {"K": n["K"], "null_max": n["null_max"], "null_median": n["null_median"],
                                                   "p": n["p"], "p_floor": n["p_floor"]} for fam, n in nulls.items()},
            "rule": rule,
            # §5's rule needs every planned draw; with fewer it is not decided (reported as None)
            "transfers": bool(transfers) if complete else None}
    if inclusion_rule:
        own = out["diffs"]["replace - none"]["follows"]
        included = bool(own.lo > 0)
        result["inclusion"] = {"own_replace_minus_unedited": stat(own), "included": included,
                               "note": "own edit steers; transfer scored" if included
                               else "own edit does not steer; transfer not scored"}
        if not included:
            for arm in result["arms"].values():
                arm["transfers"] = None
    for ref in ("replace", "moveto", "none", "own", "text"):
        if ref in out["arms"]:
            result.setdefault("reference", {})[ref] = stat(out["arms"][ref]["follows"])

    checks = {}
    rep = out["arms"].get("replace")
    # both main-run checks are about Gemma 4 at layer 20; a run scored without --m1 (another recipient) skips them.
    # The 90.5% is the main run's on t0_eval_s1: another bank's items (BridgeEvalsSpec.md) have no reference share,
    # but its centroids still come from t0_s0 extraction prompts, so they are checked against m1's.
    main_run_items = Path(record.get("bank", BANK)).name == BANK.name
    checks["replace_reproduces_main_run"] = None if rep is None or m1 is None or not main_run_items else {
        "main_run": MAIN_RUN_REPLACE, "here": stat(rep["follows"]),
        "holds": bool(rep["follows"].lo <= MAIN_RUN_REPLACE <= rep["follows"].hi)}
    checks["centroids_match_m1"] = centroid_match(run_dir / f"centroids_{exp}.npz", m1, layer)
    found = [json.loads(Path(p).read_text()) for p in preflights if Path(p).exists()]
    checks["years_last_token"] = None if not preflights else {
        "tokenizers": [f["tokenizer"] for f in found], "failures": sum(f["n_failures"] for f in found),
        "chat_template_renders": all(f.get("chat_template_renders", True) for f in found),
        "problems": [f.get("problems", {}) for f in found],
        "holds": len(found) == len(preflights) and all(f["ok"] for f in found)}
    checks["identity_rows_equal"] = "checked by tests/test_bridge.py (CPU, tiny model), not from the run's files"
    # the main-run checks are Gemma's own (forward run); without --m1 they are not part of validity
    needed = ("centroids_match_m1", "years_last_token") if m1 is not None else ("years_last_token",)
    if m1 is not None and main_run_items:
        needed = ("replace_reproduces_main_run", *needed)
    result["validity"] = {"checks": checks,
                          "all_hold": all(checks[k] is not None and checks[k]["holds"] for k in needed)}

    if source:
        src_dir, src_exp, src_layer = source
        src_out, _ = card(src_dir, src_exp, src_layer, ("replace",), ("none", "text"), B)
        (Path(src_dir) / f"card_{src_exp}_L{src_layer}.md").write_text(report_card.to_markdown(src_out))
        result["source_own_replace"] = stat(src_out["arms"]["replace"]["follows"]) if "replace" in src_out["arms"] else None
    Path(result_path).write_text(json.dumps(result, indent=1) + "\n")
    return result


def centroid_match(ours_path: Path, m1, layer: int):
    if m1 is None or not Path(m1).exists() or not ours_path.exists():
        return None
    key = f"L{layer:02d}"
    with np.load(ours_path) as a, np.load(m1) as b:
        if key not in b.files or not np.allclose(a["targets"], b["targets"]):
            return {"holds": False, "why": f"{m1} has no {key} or other targets"}
        ours, theirs = a[key].astype(np.float64), b[key].astype(np.float64)
    rel = np.linalg.norm(ours - theirs, axis=1) / np.linalg.norm(theirs, axis=1)
    cos = np.sum(ours * theirs, 1) / np.linalg.norm(ours, axis=1) / np.linalg.norm(theirs, axis=1)
    return {"max_relative_error": float(rel.max()), "median_relative_error": float(np.median(rel)),
            "min_cosine": float(cos.min()), "threshold": CENTROID_MATCH, "holds": bool(rel.max() <= CENTROID_MATCH)}


# ---- command line ------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    q = sub.add_parser("preflight")
    q.add_argument("--tokenizer", nargs="+", required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--bank", type=Path, default=BANK, help="the items' bank (default t0_eval_s1)")
    q.add_argument("--split", default="verification", help="the items' split (eval-type banks: transfer)")
    for name in ("source", "recipient"):
        q = sub.add_parser(name)
        q.add_argument("--model", required=True)
        q.add_argument("--out", type=Path, required=True, help="this model's run directory (Alan's --out)")
        q.add_argument("--tag", required=True, help="source: the exp of its centroid stage; recipient: arm names")
        q.add_argument("--layer", type=int, help="default round(n_layers / 3)")
        q.add_argument("--steer-args", default="", help="more steer_horizon.py flags, one string (smoke tests)")
    q.add_argument("--exp", default="pk", help="the exp of the recipient's own centroid stage and of the bridge rows")
    q.add_argument("--source-centroids", type=Path, required=True)
    q.add_argument("--source-centroid-key", required=True, help="e.g. L12")
    q.add_argument("--source-anchors", type=Path, required=True)
    q.add_argument("--nulls", type=int, default=19, help="draws per null family (BridgeSpec.md: 19, or 9)")
    q.add_argument("--deadline", type=float, default=math.inf, help="unix time: no arm starts after it")
    q.add_argument("--bank", type=Path, default=BANK, help="the items' bank (default t0_eval_s1)")
    q.add_argument("--split", default="verification", help="the items' split (eval-type banks: transfer)")
    q.add_argument("--reuse", type=Path, help="an earlier recipient run: its key, mapped centroids and anchors")
    q = sub.add_parser("anchors")
    q.add_argument("--model", required=True)
    q.add_argument("--out", type=Path, required=True, help="the .npz to write")
    q.add_argument("--layer", type=int)
    q = sub.add_parser("score")
    q.add_argument("--run", type=Path, required=True, help="the recipient's run directory")
    q.add_argument("--tag", required=True)
    q.add_argument("--exp", default="pk")
    q.add_argument("--layer", type=int, help="default: the recipient step's layer (bridge_<tag>.json)")
    q.add_argument("--inclusion-rule", action="store_true",
                   help="§8: decide the transfer only if the recipient's own replace beats unedited")
    q.add_argument("--m1", type=Path, help="the main run's centroids_m1.npz, for §6")
    q.add_argument("--source-run", type=Path)
    q.add_argument("--source-exp")
    q.add_argument("--source-layer", type=int)
    q.add_argument("--preflight", nargs="*", default=[], help="preflight_*.json files, for §6")
    q.add_argument("--result", type=Path, help="default <run>/bridge_result.json")
    q.add_argument("--B", type=int, default=2000)
    a = p.parse_args(argv)

    if a.step == "preflight":
        oks = [preflight(t, a.out, a.bank, a.split) for t in a.tokenizer]
        return 0 if all(oks) else 1
    if a.step == "anchors":
        run_anchors(a.model, a.out, a.layer)
        return 0
    if a.step == "score":
        source = (a.source_run, a.source_exp, a.source_layer) if a.source_run else None
        r = score(a.run, a.tag, a.exp, a.layer, a.result or a.run / "bridge_result.json", a.m1, source, a.preflight,
                  a.B, a.inclusion_rule)
        print(json.dumps({arm: v.get("transfers") for arm, v in r["arms"].items()}), flush=True)
        return 0
    layer = a.layer or default_layer(a.model)
    print(f"{a.step} {a.model}: layer {layer}" + ("" if a.layer else " = round(n_layers / 3) from its config"), flush=True)
    extra = shlex.split(a.steer_args)
    if a.step == "source":
        run_source(a.model, a.out, a.tag, layer, extra)
        return 0
    finished = run_recipient(a.model, a.out, a.tag, a.source_centroids, a.source_centroid_key, a.source_anchors,
                             layer, a.exp, a.nulls, a.deadline, extra, a.bank, a.split, a.reuse)
    return 0 if finished else 3


if __name__ == "__main__":
    sys.exit(main())
