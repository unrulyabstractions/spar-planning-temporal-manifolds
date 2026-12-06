"""Phase B (PlatoKeySpec.md §5, §7b): steer the recipient with source states mapped through a generic-anchor key.

    python -m plato.steer --out /workspace/results/plato [--deadline UNIX] [--source Qwen3-8B]
                          [--recipient google/gemma-4-31B-it] [--key text|chat] [--b1-only]

Needs plato.extract's output for both models in <out>. Writes <out>/steer_<recipient>_<key>/, each step as it finishes:
  0. run.json        source, recipient, key mode
  1. fact_swap.json  (--key text) keys fit on generic raw-text anchors only (train subjects / word ends) at the key
                     depths; the post's fact-swap test on held-out subjects picks the anchor set and the key depth.
     chat_key.json   (--key chat, §9) keys fit on chat anchors; held-out chat-anchor retrieval at word ends picks the
                     B1 key and depth, and at the answer slot picks each direction depth's key. No horizon data.
  2. direction.json  the source depth (best held-out horizon probe of the SOURCE at pre-label), the mapped
                     long-minus-short direction and the recipient-own ceiling direction.
  3. B1.npz          swap at the horizon token (S items), arms: mapped donor key, recipient self-swap, random key,
                     shuffled-pair key
     B2/B3/B4_*.npz  add at every template-suffix token (N, I, S items), arms: mapped direction, recipient-own
                     direction, N_NULL random directions of the mapped direction's norm; doses ALPHAS
Effects are far-minus-near label log-odds minus the unedited row of the same batch.
"""

import argparse
import copy
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from plato import inputs
from plato import keys as chat_keys
from plato.extract import CHAT_FRACS, FRACS, kept_layers, label_pair, load
from plato.probe import heldout_r2
from plato.rotation import fit_key, map_direction, map_states, random_key, shuffled_key
from steer.layers import edit

KEY_FRACS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)      # where the post finds keys (22-38% of depth), plus margin
DIRECTION_FRACS = (0.4, 0.5, 0.55, 0.63, 0.7)     # candidate source depths for the added direction
TEAM_FRAC = 0.63                                  # Gemma 4 31B layer 38 of 60, the team's target; secondary
ANCHOR_SETS = ("facts", "text", "both")
N_SWAP = 200
MIN_ANCHORS = 500                                 # an anchor set with fewer pairs is not a candidate key
N_NULL = 20
ALPHAS = (-4.0, -1.0, 1.0, 4.0)
CHUNK = 16
NULL_CHUNK = 64            # run 5's null-key swaps: 400 rows per item on the cached prefix
CACHE_TOLERANCE = 1.0      # logits; bf16 batch-shape noise was 0.12-0.44 on Gemma 4 (2026-12-03). Exactness is
                           # tested in fp32 on CPU (tests/test_plato.py); a wrong position is off by more


def load_states(out, name):
    d = out / name
    return {"meta": json.loads((d / "meta.json").read_text()),
            **{p.stem: dict(np.load(p)) for p in d.glob("*.npz")}}


def is_train_subject(subject):
    return zlib.crc32(subject.encode()) % 5 != 0


def anchor_rows(src, rec, kind, li):
    """Paired train anchors at depth index li: facts both models recall (true answer in their top 5), train subjects;
    text word ends both tokenizers split at. A row either model stored as inf is dropped: some models (Apertus-8B)
    have activations past float16's range, and one such row makes the key NaN."""
    parts = []
    if kind in ("facts", "both"):
        ok = (src["facts"]["rank"] < 5) & (rec["facts"]["rank"] < 5)
        ok &= np.array([is_train_subject(s) for s in src["facts"]["subject"]])
        parts.append(finite_pairs(src["facts"]["states"][ok, li], rec["facts"]["states"][ok, li]))
    if kind in ("text", "both"):
        ok = src["text"]["found"] & rec["text"]["found"]
        parts.append(finite_pairs(src["text"]["states"][ok, li], rec["text"]["states"][ok, li]))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def finite_pairs(a, b):
    """Rows of the paired states where both are finite."""
    ok = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
    return a[ok], b[ok]


@torch.no_grad()
def fact_swap_hits(model, layer, seqs, keys, vectors, answers, batch=32):
    """Replace the state at each recipient prompt's last subject token by vectors[i] at `layer`; True where the
    recipient's top next token is answers[i] (the donor fact's answer)."""
    device = next(model.parameters()).device
    hits = []
    for start in range(0, len(seqs), batch):
        rows = range(start, min(start + batch, len(seqs)))
        width = max(len(seqs[i]) for i in rows)
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, i in enumerate(rows):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, :len(seqs[i])] = 1
        vec = torch.tensor(np.stack([vectors[i] for i in rows]), dtype=model.dtype, device=device)
        pos = torch.tensor([keys[i] for i in rows], device=device)

        def replace(h):
            h = h.clone()
            h[torch.arange(len(rows), device=device), pos] = vec
            return h

        with edit(model, layer, replace):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        lasts = torch.tensor([len(seqs[i]) - 1 for i in rows], device=device)
        top = logits[torch.arange(len(rows), device=device), lasts].argmax(-1).cpu().numpy()
        hits += [top[r] == answers[i] for r, i in enumerate(rows)]
    return np.array(hits)


def swap_pairs(src, rec, rec_enc, rng):
    """Held-out (recipient fact, donor fact) pairs with the same relation and different recipient answer tokens,
    both recalled by both models."""
    ok = (src["facts"]["rank"] < 5) & (rec["facts"]["rank"] < 5)
    ok &= ~np.array([is_train_subject(s) for s in src["facts"]["subject"]])
    test = np.flatnonzero(ok)
    relation = rec["facts"]["relation"]
    pairs = []
    for y in rng.permutation(test):
        same = [x for x in test if relation[x] == relation[y] and rec_enc[x]["answer"] != rec_enc[y]["answer"]]
        if same:
            pairs.append((int(y), int(rng.choice(same))))
        if len(pairs) == N_SWAP:
            break
    return pairs


def choose_key(model, tok, src, rec, rec_layers, device, out, rng):
    rec_enc = [inputs.encode_fact(tok, r) for r in inputs.fact_rows()]
    pairs = swap_pairs(src, rec, rec_enc, rng)
    ys, xs = [p[0] for p in pairs], [p[1] for p in pairs]
    seqs, keys = [rec_enc[y]["ids"] for y in ys], [rec_enc[y]["key"] for y in ys]
    answers = [rec_enc[x]["answer"] for x in xs]

    def accuracy(vectors, li):
        return float(fact_swap_hits(model, rec_layers[li], seqs, keys, vectors, answers).mean())

    table, keys_fit = [], {}
    for frac in KEY_FRACS:
        li = FRACS.index(frac)
        row = {"frac": frac, "src_layer": src["meta"]["layers"][li], "rec_layer": rec_layers[li],
               "self_swap": accuracy(rec["facts"]["states"][xs, li], li),
               "no_swap": accuracy(rec["facts"]["states"][ys, li], li)}
        for kind in ANCHOR_SETS:
            za, zb = anchor_rows(src, rec, kind, li)
            key = keys_fit[kind, li] = fit_key(za, zb, device)
            row[kind] = accuracy(map_states(key, src["facts"]["states"][xs, li]), li)
            row[f"n_{kind}"] = len(za)
        table.append(row)
        print("  fact swap", row, flush=True)
    # Ties (e.g. all zero) go to the larger anchor set: max keeps the first of equals, and reversed puts "both" first.
    usable = [k for k in ANCHOR_SETS if all(r[f"n_{k}"] >= MIN_ANCHORS for r in table)]
    best = max(table, key=lambda r: max(r[k] for k in usable))
    kind = max(reversed(usable), key=lambda k: best[k])
    li = FRACS.index(best["frac"])
    za, zb = anchor_rows(src, rec, kind, li)
    controls = {"random_key": accuracy(map_states(random_key(keys_fit[kind, li], rng), src["facts"]["states"][xs, li]), li),
                "shuffled_key": accuracy(map_states(shuffled_key(za, zb, rng, device), src["facts"]["states"][xs, li]), li)}
    result = {"n_pairs": len(pairs), "table": table, "anchor_set": kind, "key_frac": best["frac"],
              "controls_at_choice": controls}
    (out / "fact_swap.json").write_text(json.dumps(result, indent=1))
    print("  chose", kind, best["frac"], controls, flush=True)
    return kind, li, keys_fit


def choose_chat_key(src, rec, device, out, rng):
    """§9: the B1 key and depth by held-out word-end retrieval over the key depths the chat anchors were kept at."""
    choices = [chat_keys.choose(src, rec, frac, "words", device) for frac in KEY_FRACS if frac in CHAT_FRACS]
    best = max(choices, key=lambda c: c["choice"]["retrieval"])
    za, zb = chat_pairs_for(src, rec, best)

    def draw_shuffled(r):
        return chat_keys.fit(best["choice"], za, zb[r.permutation(len(zb))], device)
    shuffled = draw_shuffled(rng)
    (out / "chat_key.json").write_text(json.dumps(
        {"b1": {"frac": best["frac"], "choice": best["choice"]},
         "tables": {str(c["frac"]): c["table"] for c in choices}}, indent=1))
    print("  chat key for B1:", best["frac"], best["choice"], flush=True)
    return FRACS.index(best["frac"]), best["key"], shuffled, draw_shuffled


def chat_pairs_for(src, rec, chosen):
    return chat_keys.chat_pairs(src, rec, chosen["frac"], chat_keys.SUBSETS[chosen["choice"]["positions"]], train=True)


def prefix_cache(model, ids):
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids], device=device), use_cache=True).past_key_values


@torch.no_grad()
def steered_logodds(model, ids, split, layer, vectors, mode, labels, cache=None):
    """Far-minus-near log-odds for one prompt under len(vectors) edits at `layer`, batched.
    mode 'add': vectors[r] is added at every position >= split; 'replace': position split is set to vectors[r]
    (rows of NaN are left unedited). With `cache` (the prefix ids[:split] already run) only the tail is run."""
    device = next(model.parameters()).device
    vec = torch.tensor(np.asarray(vectors), dtype=torch.float32, device=device)
    edited = ~torch.isnan(vec).any(1)
    vec = torch.nan_to_num(vec).to(model.dtype)
    rows = len(vec)
    if cache is not None:
        cache = copy.deepcopy(cache)
        cache.batch_repeat_interleave(rows)
        run_ids, start = ids[split:], 0
    else:
        run_ids, start = ids, split

    def fn(h):
        h = h.clone()
        if mode == "add":
            h[:, start:] += vec[:, None, :]
        else:
            h[edited, start] = vec[edited]
        return h

    with edit(model, layer, fn):
        logits = model(input_ids=torch.tensor([run_ids] * rows, device=device), past_key_values=cache,
                       logits_to_keep=1).logits[:, -1].float()
    near, far = labels
    return (logits[:, far] - logits[:, near]).cpu().numpy()


def run_arms(model, ids, split, layer, vectors, mode, labels, use_cache, chunk=CHUNK):
    """All rows in chunks of `chunk`, each chunk led by an unedited row; returns the edited rows' effects
    (log-odds minus their chunk's unedited row) and the first unedited row's log-odds."""
    d = vectors.shape[1]
    cache = prefix_cache(model, ids[:split]) if use_cache else None
    blank = np.full((1, d), np.nan) if mode == "replace" else np.zeros((1, d))
    effects, base = [], None
    for start in range(0, len(vectors), chunk - 1):
        lo = steered_logodds(model, ids, split, layer, np.concatenate([blank, vectors[start:start + chunk - 1]]),
                             mode, labels, cache)
        base = lo[0] if base is None else base
        effects.append(lo[1:] - lo[0])
    return np.concatenate(effects), base


def check_cache(model, tok, items, rec, layer, d):
    """The cached-prefix path must reproduce the full forward's unedited log-odds (from extraction)."""
    s_index = {i: n for n, i in enumerate(rec["S"]["ids"])}
    diffs = []
    for it in items[:5]:
        enc = inputs.encode_item(tok, it)
        _, base = run_arms(model, enc["ids"], enc["tail"], layer, np.zeros((1, d)), "add",
                           label_pair(tok, it["near_label"]), use_cache=True)
        diffs.append(abs(base - rec["S"]["logodds"][s_index[it["id"]]]))
    print(f"  cache check: |cached - full| log-odds {np.round(diffs, 3)}", flush=True)
    return max(diffs) < CACHE_TOLERANCE, diffs


def long_minus_short(states_last, log_h):
    median = np.median(log_h)
    x = states_last.astype(np.float64)
    return x[log_h >= median].mean(0) - x[log_h < median].mean(0)


def null_key_vectors(key, draw_shuffled, src_states, k, rng, device):
    """[2k, n, d_rec]: the donor states [n, d_src] mapped by k random keys (the key's means and gain, a random map)
    and by k keys fit on shuffled anchor pairs (PlatoKeySpec.md §11). Only the mapped states are kept, not the keys
    (a 4096 x 5376 key is 176 MB in float64)."""
    random_rows = [map_states(random_key(key, rng, device), src_states).astype(np.float32) for _ in range(k)]
    shuffled = [map_states(draw_shuffled(rng), src_states).astype(np.float32) for _ in range(k)]
    return np.stack(random_rows + shuffled)


def b1_key_null(model, tok, src, key, draw_shuffled, key_li, layer, b1_ids, use_cache, args, steer_out):
    """Run 5 (§11): the B1 swap of every item B1 reached, with each null key's mapped donor state; B1_null.npz holds
    effects [items, 2k] (random keys, then shuffled keys). Its own generator (seed 1) leaves B1's draws unchanged."""
    items = inputs.horizon_items()
    by_id = {it["id"]: it for it in items}
    donor_of = {it["recipient"]: it for it in items if it["set"] == "SD"}
    assert len(donor_of) == sum(it["set"] == "SD" for it in items), "an S item with two donors"
    sd_index = {i: n for n, i in enumerate(src["SD"]["ids"])}
    donors = [donor_of[i] for i in b1_ids]
    src_states = src["SD"]["states"][[sd_index[dn["id"]] for dn in donors], key_li, 0].astype(np.float64)
    vectors = null_key_vectors(key, draw_shuffled, src_states, args.null_keys, np.random.default_rng(1), args.device)
    effects, done, chunk = [], [], NULL_CHUNK
    for n, item_id in enumerate(b1_ids):
        if time.time() > args.deadline:
            break
        it = by_id[item_id]
        enc = inputs.encode_item(tok, it)
        while True:
            try:
                eff, _ = run_arms(model, enc["ids"], enc["key"], layer, vectors[:, n], "replace",
                                  label_pair(tok, it["near_label"]), use_cache, chunk=chunk)
                break
            except torch.cuda.OutOfMemoryError:     # Gemma 4 31B leaves ~18 GB of an 80 GB card for the rows
                if chunk <= CHUNK:
                    raise
                chunk //= 2
                torch.cuda.empty_cache()
                print(f"  out of memory: null-key chunk now {chunk}", flush=True)
        effects.append(eff)
        done.append(item_id)
        if n % 20 == 0:
            print(f"  null keys: item {n + 1}/{len(b1_ids)}", flush=True)
    k = args.null_keys
    np.savez(steer_out / "B1_null.npz", effects=np.array(effects), ids=np.array(done),
             donor_sign=np.array([donor_of[i]["donor_sign"] for i in done]),
             family=np.array(["random"] * k + ["shuffled"] * k), layer=layer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="Qwen3-8B")
    ap.add_argument("--recipient", default="google/gemma-4-31B-it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--deadline", type=float, default=float("inf"), help="unix time: stop starting new items")
    ap.add_argument("--key", choices=("text", "chat"), default="text")
    ap.add_argument("--b1-only", action="store_true", help="stop after B1 (run 4, PlatoKeySpec.md §10)")
    ap.add_argument("--null-keys", type=int, default=0,
                    help="also swap with this many random and this many shuffled keys (run 5, PlatoKeySpec.md §11)")
    args = ap.parse_args()
    out = Path(args.out)
    steer_out = out / f"steer_{args.recipient.split('/')[-1]}_{args.key}"
    steer_out.mkdir(parents=True, exist_ok=True)
    (steer_out / "run.json").write_text(json.dumps({"source": args.source, "recipient": args.recipient.split("/")[-1],
                                                    "key": args.key, "b1_only": args.b1_only,
                                                    "null_keys": args.null_keys}))
    rng = np.random.default_rng(0)
    t0 = time.time()

    src = load_states(out, args.source)
    rec = load_states(out, args.recipient.split("/")[-1])
    tok, model = load(args.recipient, args.device)
    rec_layers = kept_layers(model)
    assert rec_layers == rec["meta"]["layers"]
    print(f"loaded in {time.time() - t0:.0f}s; recipient layers {rec_layers}", flush=True)

    # 1. The key, chosen without horizon data.
    if args.key == "text":
        kind, key_li, keys_fit = choose_key(model, tok, src, rec, rec_layers, args.device, steer_out, rng)
        key = keys_fit[kind, key_li]
        za, zb = anchor_rows(src, rec, kind, key_li)

        def draw_shuffled(r):
            return shuffled_key(za, zb, r, args.device)
        shuffled = draw_shuffled(rng)

        def direction_key(li):
            return keys_fit.get((kind, li)) or fit_key(*anchor_rows(src, rec, kind, li), args.device), kind
    else:
        kind = "chat"
        key_li, key, shuffled, draw_shuffled = choose_chat_key(src, rec, args.device, steer_out, rng)

        def direction_key(li):
            chosen = chat_keys.choose(src, rec, FRACS[li], "last", args.device)
            return chosen["key"], {"choice": chosen["choice"], "table": chosen["table"]}

    # 2. Directions. The source depth is chosen on the source alone.
    s_log_h = src["S"]["log_h"]
    r2 = {f: float(heldout_r2(src["S"]["states"][:, FRACS.index(f), 2], s_log_h)) for f in DIRECTION_FRACS}
    primary = max(r2, key=r2.get)
    fracs = [primary] + ([TEAM_FRAC] if TEAM_FRAC != primary else [])
    directions = {}
    for frac in fracs:
        li = FRACS.index(frac)
        dir_key, key_info = direction_key(li)
        mapped = map_direction(dir_key, long_minus_short(src["S"]["states"][:, li, 2], s_log_h))
        own = long_minus_short(rec["S"]["states"][:, li, 2], rec["S"]["log_h"])
        nulls = rng.normal(size=(N_NULL, len(mapped)))
        nulls *= np.linalg.norm(mapped) / np.linalg.norm(nulls, axis=1, keepdims=True)
        directions[frac] = {"layer": rec_layers[li], "vectors": np.vstack([mapped, own, nulls]), "key": key_info,
                            "cos_mapped_own": float(mapped @ own / np.linalg.norm(mapped) / np.linalg.norm(own)),
                            "norm_mapped": float(np.linalg.norm(mapped)), "norm_own": float(np.linalg.norm(own))}
    (steer_out / "direction.json").write_text(json.dumps(
        {"source_probe_r2": r2, "primary_frac": primary, "fracs": fracs, "anchor_set": kind,
         **{str(f): {k: v for k, v in d.items() if k != "vectors"} for f, d in directions.items()}}, indent=1))
    print("  directions", {f: (d["layer"], round(d["cos_mapped_own"], 3)) for f, d in directions.items()}, flush=True)

    items = inputs.horizon_items()
    by_id = {it["id"]: it for it in items}
    donors = [it for it in items if it["set"] == "SD"]
    steered_s = [by_id[dn["recipient"]] for dn in donors]
    d_rec = rec["S"]["states"].shape[-1]
    use_cache, diffs = check_cache(model, tok, steered_s, rec, rec_layers[key_li], d_rec)
    (steer_out / "cache_check.json").write_text(json.dumps({"use_cache": bool(use_cache), "diffs": list(map(float, diffs))}))
    if not use_cache:
        fracs = fracs[:1]      # full forwards cost ~10x more: the primary depth only

    def out_of_time():
        return time.time() > args.deadline

    # 3. B1: swap the horizon token's state for the donor's.
    arm_keys = {"mapped": key, "random_key": random_key(key, rng), "shuffled_key": shuffled}
    sd_index = {i: n for n, i in enumerate(src["SD"]["ids"])}
    rd_index = {i: n for n, i in enumerate(rec["SD"]["ids"])}
    ss_index = {i: n for n, i in enumerate(src["S"]["ids"])}
    rs_index = {i: n for n, i in enumerate(rec["S"]["ids"])}
    b1, b1_ids, signs = [], [], []
    for dn, it in zip(donors, steered_s):
        if out_of_time():
            break
        enc = inputs.encode_item(tok, it)
        src_key_state = src["SD"]["states"][sd_index[dn["id"]], key_li, 0][None]
        # Exploratory arm (added 2026-12-03 after run 1, not pre-registered): the recipient's own key state plus the
        # mapped source difference (donor key - own key). The key's means come from raw-text anchors, so a fully
        # mapped state (the "mapped" arm) can sit off the chat-prompt distribution; in a difference they cancel.
        src_own_key = src["S"]["states"][ss_index[it["id"]], key_li, 0][None].astype(np.float64)
        rec_own_key = rec["S"]["states"][rs_index[it["id"]], key_li, 0][None].astype(np.float64)
        mapped_delta = rec_own_key + map_direction(key, src_key_state.astype(np.float64) - src_own_key)
        vectors = np.vstack([map_states(k, src_key_state) for k in arm_keys.values()]
                            + [rec["SD"]["states"][rd_index[dn["id"]], key_li, 0][None].astype(np.float64), mapped_delta])
        eff, _ = run_arms(model, enc["ids"], enc["key"], rec_layers[key_li], vectors, "replace",
                          label_pair(tok, it["near_label"]), use_cache)
        b1.append(eff)
        b1_ids.append(it["id"])
        signs.append(dn["donor_sign"])
    np.savez(steer_out / "B1.npz", effects=np.array(b1), arms=np.array(list(arm_keys) + ["self_swap", "mapped_delta"]),
             ids=np.array(b1_ids), donor_sign=np.array(signs), layer=rec_layers[key_li])
    print(f"  B1 {len(b1)} items, {time.time() - t0:.0f}s", flush=True)
    if args.null_keys:
        b1_key_null(model, tok, src, key, draw_shuffled, key_li, rec_layers[key_li], b1_ids, use_cache, args,
                    steer_out)
        print(f"  B1 null keys done, {time.time() - t0:.0f}s", flush=True)
    if args.b1_only:
        return

    # 4. B2-B4: add the directions on N, I and S items.
    sets = {"B2": [it for it in items if it["set"] == "N"], "B3": [it for it in items if it["set"] == "I"],
            "B4": steered_s}
    for frac in fracs:
        d = directions[frac]
        doses = np.concatenate([a * d["vectors"] for a in ALPHAS])     # dose-major: [alpha][vector]
        for name, chosen in sets.items():
            effects, bases, ids = [], [], []
            for it in chosen:
                if out_of_time():
                    break
                enc = inputs.encode_item(tok, it)
                eff, base = run_arms(model, enc["ids"], enc["tail"], d["layer"], doses, "add",
                                     label_pair(tok, it["near_label"]), use_cache)
                effects.append(eff.reshape(len(ALPHAS), -1))
                bases.append(base)
                ids.append(it["id"])
            np.savez(steer_out / f"{name}_frac{frac}.npz", effects=np.array(effects), base=np.array(bases),
                     ids=np.array(ids), alphas=np.array(ALPHAS), layer=d["layer"],
                     vectors=np.array(["mapped", "own"] + [f"null{i}" for i in range(N_NULL)]))
            print(f"  {name} frac {frac}: {len(effects)} items, {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
