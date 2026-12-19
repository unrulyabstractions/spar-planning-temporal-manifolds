"""Hidden states of one model on the anchors and the horizon sets, at a fixed grid of relative depths.

    python -m plato.extract --model google/gemma-4-31B-it --out /workspace/results/plato [--device cuda] [--sets ...]

Writes <out>/<model name>/ with meta.json and one npz per set:
  facts.npz   states [n, L, d] at the last subject token; rank of the true answer's first token at the last position
  text.npz    states [n_anchors, L, d] at word ends; `found` marks anchors this tokenizer has a token boundary at
  S/N/I/SD.npz  states [n, L, 3, d] at (key, tail, last) (zeros where there is no key); far-minus-near label log-odds
  chat.npz    states [n, len(CHAT_FRACS), 6, d] of the chat anchors (inputs.CHAT_POSITIONS; zeros where this
              tokenizer has no token at a word end), at the CHAT_FRACS depths only; ' b' minus ' a' log-odds
States are float16. Layer L is the output of decoder block L (steer.layers), at round(f * n_layers) for f in FRACS.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "steering"))
from steer.layers import capture, n_layers  # noqa: E402

from plato import inputs  # noqa: E402

FRACS = (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.55, 0.63, 0.7, 0.8, 0.9)
HORIZON_SETS = ("S", "N", "I", "SD")
CHAT_FRACS = (0.2, 0.3, 0.4, 0.5, 0.55, 0.63, 0.7)   # the key and direction depths; all 12 would be ~2x the disk


def load(model_id, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return tok, model


def kept_layers(model):
    """One layer per entry of FRACS, in FRACS order, so state index i means FRACS[i] in every model."""
    n = n_layers(model)
    return [min(max(round(f * n), 1), n - 1) for f in FRACS]


def label_pair(tok, near_label):
    """(near id, far id) of the label tokens as emitted after the prefill ' a' / ' b'."""
    a, b = (tok.encode(" " + x, add_special_tokens=False) for x in "ab")
    assert len(a) == len(b) == 1, (a, b)
    return (a[0], b[0]) if near_label == "a" else (b[0], a[0])


def equal_length_batches(seqs, batch_tokens):
    """Index batches of sequences of one length each (no padding, one last position), at most batch_tokens tokens."""
    by_length = {}
    for i, s in enumerate(seqs):
        by_length.setdefault(len(s), []).append(i)
    batches = []
    for length, rows in sorted(by_length.items()):
        size = max(1, batch_tokens // length)
        batches += [rows[j:j + size] for j in range(0, len(rows), size)]
    return batches


@torch.no_grad()
def forward_states(model, layers, seqs, positions, read_ids, batch_tokens=6000, show=""):
    """Batched forwards over sequences of equal length. seqs: id lists; positions: per seq a list of k positions
    (-1 -> zeros); read_ids: per seq a list of m token ids whose logits are read at the seq's last position.
    Returns states [n, len(layers), k, d] float16, read logits [n, m] float32, rank of read_ids[i][0] [n]."""
    device = next(model.parameters()).device
    k, m = len(positions[0]), len(read_ids[0])
    states, picked, rank = None, np.zeros((len(seqs), m), np.float32), np.zeros(len(seqs), np.int64)
    batches, t0 = equal_length_batches(seqs, batch_tokens), time.time()
    for b, rows in enumerate(batches):
        ids = torch.tensor([seqs[i] for i in rows], device=device)
        with capture(model, layers) as acts:
            logits = model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
        if states is None:
            states = np.zeros((len(seqs), len(layers), k, acts[layers[0]].shape[-1]), np.float16)
        pos = torch.tensor([[max(p, 0) for p in positions[i]] for i in rows], device=device)
        valid = torch.tensor([[p >= 0 for p in positions[i]] for i in rows], device=device)
        batch_index = torch.arange(len(rows), device=device)[:, None]
        for li, layer in enumerate(layers):
            got = acts[layer][batch_index, pos] * valid[..., None]
            states[rows, li] = got.float().cpu().numpy().astype(np.float16)
        reads = torch.tensor([read_ids[i] for i in rows], device=device)
        chosen = logits.gather(1, reads)
        picked[rows] = chosen.cpu().numpy()
        rank[rows] = (logits > chosen[:, :1]).sum(1).cpu().numpy()
        if show and (b % 20 == 0 or b == len(batches) - 1):
            print(f"  {show}: batch {b + 1}/{len(batches)} ({time.time() - t0:.0f}s)", flush=True)
    return states, picked, rank


def run_horizon_sets(tok, model, layers, out, sets):
    items = inputs.horizon_items()
    for name in sets:
        chosen = [it for it in items if it["set"] == name]
        enc = [inputs.encode_item(tok, it) for it in chosen]
        reads = [list(label_pair(tok, it["near_label"])) for it in chosen]
        states, picked, _ = forward_states(model, layers, [e["ids"] for e in enc],
                                           [[e["key"], e["tail"], e["last"]] for e in enc], reads, show=name)
        np.savez(out / f"{name}.npz", states=states, logodds=picked[:, 1] - picked[:, 0],
                 ids=np.array([it["id"] for it in chosen]), positions=np.array(["key", "tail", "last"]),
                 log_h=np.array([np.nan if it["log_h"] is None else it["log_h"] for it in chosen]),
                 regime=np.array([it["regime"] for it in chosen]))


def run_facts(tok, model, layers, out):
    rows = inputs.fact_rows()
    enc = [inputs.encode_fact(tok, r) for r in rows]
    states, _, rank = forward_states(model, layers, [e["ids"] for e in enc], [[e["key"]] for e in enc],
                                     [[e["answer"]] for e in enc], batch_tokens=12000, show="facts")
    np.savez(out / "facts.npz", states=states[:, :, 0], rank=rank,
             relation=np.array([r["relation_id"] for r in rows]), subject=np.array([r["subject"] for r in rows]))


def run_text(tok, model, layers, out):
    rows = inputs.text_rows()
    enc = [inputs.encode_text(tok, r) for r in rows]
    states, _, _ = forward_states(model, layers, [e["ids"] for e in enc], [e["keys"] for e in enc],
                                  [[0] for _ in enc], batch_tokens=12000, show="text")
    found = np.array([[k >= 0 for k in e["keys"]] for e in enc]).reshape(-1)
    n, n_layers_kept, k, d = states.shape
    np.savez(out / "text.npz", states=states.transpose(0, 2, 1, 3).reshape(n * k, n_layers_kept, d), found=found)


def run_chat(tok, model, layers, out):
    rows = inputs.chat_anchor_rows()
    enc = [inputs.encode_chat_anchor(tok, r) for r in rows]
    a, b = label_pair(tok, "a")
    states, picked, _ = forward_states(model, [layers[FRACS.index(f)] for f in CHAT_FRACS], [e["ids"] for e in enc],
                                       [e["keys"] for e in enc], [[a, b] for _ in enc], show="chat")
    np.savez(out / "chat.npz", states=states, fracs=np.array(CHAT_FRACS), positions=np.array(inputs.CHAT_POSITIONS),
             ids=np.array([r["id"] for r in rows]), b_minus_a=picked[:, 1] - picked[:, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sets", default="facts,text,chat,S,N,I,SD")
    args = ap.parse_args()
    out = Path(args.out) / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok, model = load(args.model, args.device)
    layers = kept_layers(model)
    print(f"{args.model}: {n_layers(model)} blocks, kept layers {layers}, loaded in {time.time() - t0:.0f}s", flush=True)
    sets = args.sets.split(",")
    if "facts" in sets:
        run_facts(tok, model, layers, out)
    if "text" in sets:
        run_text(tok, model, layers, out)
    if "chat" in sets:
        run_chat(tok, model, layers, out)
    run_horizon_sets(tok, model, layers, out, [s for s in sets if s in HORIZON_SETS])
    (out / "meta.json").write_text(json.dumps({"model": args.model, "n_layers": n_layers(model), "layers": layers,
                                               "fracs": FRACS, "sets": sets, "seconds": time.time() - t0}, indent=1))
    print(f"wrote {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
