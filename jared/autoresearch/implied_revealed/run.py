"""Box runs for SPEC.md §3 (forward passes and generation only; analysis is local).

  A  thinking off, fp32 (TF32 matmuls): y = logit(far) - logit(near) at `I choose:` for every bank row, and the
     residual stream (input of decoder layer L) at the cue / age / prompt-end sites for the 50x and fit rows
  V  the verbal estimate: greedy thinking-off reply (<= 16 tokens) to each context's horizon question
  G  thinking on, bf16, greedy, cap 4096: reasoning for think.jsonl in its (interleaved) order, until the deadline
  S  fp32: each trace teacher-forced with `</think>\\n\\nI choose:` (force-closed at the cap), y read there

    python run.py --phase AVGS --out /workspace/results/imp --deadline <unix time>
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-8B"
LAYERS = (8, 16, 24)
SITES = ("cue_mean", "cue_last", "age_tok", "prompt_end")
BATCH = 64
GEN_BATCH = 48
GEN_CAP = 4096
VERBAL_TOKENS = 16
S_RESERVE_S = 12 * 60          # G stops starting batches this long before the deadline, leaving time for S
CHOICE_RE = re.compile(r"I\s+choose\s*:?[\s*_`]*\(?([ab])(?![a-z0-9])", re.I)


def log(msg):
    print(f"== {time.strftime('%H:%M:%S')} {msg}", flush=True)


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def load(dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    return tok, model


def free():
    """Return the memory of models the caller has dropped every reference to."""
    import gc
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def forward_y(model, rows, capture=False):
    """One right-padded batch: y and the two labels' mass at each row's last position; with `capture`, the state at
    each site and layer ([batch, d] per (layer, site); NaN where a row has no such site)."""
    n = max(len(r["input_ids"]) for r in rows)
    ids = torch.zeros((len(rows), n), dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for b, r in enumerate(rows):
        ids[b, :len(r["input_ids"])] = torch.tensor(r["input_ids"])
        mask[b, :len(r["input_ids"])] = 1
    store, handles = {}, []
    if capture:
        for L in LAYERS:
            def pre(module, args, kwargs, L=L):
                store[L] = (args[0] if args else kwargs["hidden_states"]).detach()
            handles.append(model.model.layers[L].register_forward_pre_hook(pre, with_kwargs=True))
    try:
        out = model.model(input_ids=ids.cuda(), attention_mask=mask.cuda())
    finally:
        for h in handles:
            h.remove()
    bidx = torch.arange(len(rows), device="cuda")
    read = torch.tensor([len(r["input_ids"]) - 1 for r in rows], device="cuda")
    logits = out.last_hidden_state[bidx, read].float() @ model.lm_head.weight.float().T
    lse = torch.logsumexp(logits, -1)
    near = torch.tensor([r["near_id"] for r in rows], device="cuda")
    far = torch.tensor([r["far_id"] for r in rows], device="cuda")
    res = {"y": (logits[bidx, far] - logits[bidx, near]).cpu().numpy(),
           "mass": (torch.exp(logits[bidx, near] - lse) + torch.exp(logits[bidx, far] - lse)).cpu().numpy()}
    if capture:
        d = model.config.hidden_size
        for L in LAYERS:
            h = store[L].float()
            for site in SITES:
                arr = torch.full((len(rows), d), float("nan"), device="cuda")
                for b, r in enumerate(rows):
                    p = r["pos"]
                    if site == "cue_mean" and p["cue_first"] is not None:
                        arr[b] = h[b, p["cue_first"]:p["cue_last"] + 1].mean(0)
                    elif site != "cue_mean" and p[site] is not None:
                        arr[b] = h[b, p[site]]
                res[(L, site)] = arr.cpu().numpy()
    return res


def phase_a(out: Path):
    bank = read_jsonl(HERE / "bank.jsonl")
    tok, model = load(torch.float32)
    keep = [i for i, r in enumerate(bank) if r["kind"] == "fit" or r["ratio"] == 50]
    slot = {i: k for k, i in enumerate(keep)}
    d = model.config.hidden_size
    states = {(L, s): np.full((len(keep), d), np.nan, dtype=np.float16) for L in LAYERS for s in SITES}
    order = sorted(range(len(bank)), key=lambda i: (bank[i]["kind"] != "sweep" or bank[i]["ratio"] != 50,
                                                    len(bank[i]["input_ids"])))
    ys = {}
    t0 = time.time()
    for k in range(0, len(order), BATCH):
        idx = order[k:k + BATCH]
        cap = any(i in slot for i in idx)
        res = forward_y(model, [bank[i] for i in idx], capture=cap)
        for j, i in enumerate(idx):
            ys[i] = (float(res["y"][j]), float(res["mass"][j]))
            if cap and i in slot:
                for key in states:
                    states[key][slot[i]] = res[key][j]
        if k == 0 or (k // BATCH) % 20 == 0:
            done = k + len(idx)
            log(f"A {done}/{len(bank)} rows, {done / (time.time() - t0):.1f} rows/s")
    with open(out / "A_rows.jsonl", "w") as f:
        for i, r in enumerate(bank):
            f.write(json.dumps({"uid": r["uid"], "y": ys[i][0], "mass": ys[i][1]}) + "\n")
    np.savez(out / "A_states.npz", uids=np.array([bank[i]["uid"] for i in keep]),
             **{f"L{L}_{s}": v for (L, s), v in states.items()})
    log(f"A done: {len(bank)} rows in {time.time() - t0:.0f} s")
    return tok, model


@torch.no_grad()
def generate(tok, model, prompts: list[list[int]], max_new: int) -> list[list[int]]:
    """Greedy, left-padded; each reply cut at the first end-of-turn token (kept out)."""
    pad = tok.pad_token_id
    n = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), n), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), n), dtype=torch.long)
    for b, p in enumerate(prompts):
        ids[b, n - len(p):] = torch.tensor(p)
        mask[b, n - len(p):] = 1
    end_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    out = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=max_new, do_sample=False,
                         eos_token_id=end_ids, pad_token_id=pad, temperature=None, top_p=None, top_k=None)
    replies = []
    for row in out[:, n:].tolist():
        end = next((k for k, t in enumerate(row) if t in end_ids), None)
        replies.append(row if end is None else row[:end])
    return replies


def phase_v(out: Path, tok, model):
    rows = read_jsonl(HERE / "verbal.jsonl")
    tok.padding_side = "left"
    recs = []
    for k in range(0, len(rows), BATCH):
        batch = rows[k:k + BATCH]
        for r, g in zip(batch, generate(tok, model, [r["input_ids"] for r in batch], VERBAL_TOKENS)):
            recs.append({"ctx": r["ctx"], "cls": r["cls"], "reply": tok.decode(g, skip_special_tokens=True)})
    with open(out / "verbal.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    log(f"V done: {len(recs)} replies; e.g. {recs[0]['ctx']!r}: {recs[0]['reply']!r}")


def phase_g(out: Path, deadline: float):
    rows = read_jsonl(HERE / "think.jsonl")
    path = out / "G_traces.jsonl"
    done = {json.loads(line)["uid"] for line in open(path)} if path.exists() else set()
    todo = [r for r in rows if r["uid"] not in done]
    if not todo:
        log("G: nothing to do")
        return
    tok, model = load(torch.bfloat16)
    end_think = tok.convert_tokens_to_ids("</think>")
    t0, n_done = time.time(), 0
    for k in range(0, len(todo), GEN_BATCH):
        if time.time() > deadline - S_RESERVE_S:
            log(f"G: deadline reached, {len(todo) - k} traces not generated")
            break
        batch = todo[k:k + GEN_BATCH]
        tb = time.time()
        gens = generate(tok, model, [r["input_ids"] for r in batch], GEN_CAP)
        with open(path, "a") as f:
            for r, g in zip(batch, gens):
                f.write(json.dumps({"uid": r["uid"], "gen": g, "closed": end_think in g, "n": len(g)}) + "\n")
        n_done += len(batch)
        log(f"G {n_done}/{len(todo)} traces, batch {time.time() - tb:.0f} s, "
            f"{sum(end_think not in g for g in gens)} unclosed, {n_done / (time.time() - t0) * 60:.1f} traces/min")
    del model
    free()


def phase_s(out: Path):
    rows = {r["uid"]: r for r in read_jsonl(HERE / "think.jsonl")}
    traces = read_jsonl(out / "G_traces.jsonl")
    tok, model = load(torch.float32)
    end_think = tok.convert_tokens_to_ids("</think>")
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    tail = tok("\n\nI choose:", add_special_tokens=False)["input_ids"]
    items = []
    for t in traces:
        r, g = rows[t["uid"]], t["gen"]
        think = g[:g.index(end_think) + 1] if end_think in g else g + nl + [end_think]
        answer = tok.decode(g[g.index(end_think) + 1:], skip_special_tokens=True) if end_think in g else ""
        m = CHOICE_RE.search(answer)
        label = m[1].lower() if m else None
        far_label = "b" if r["near_first"] else "a"
        items.append({"uid": t["uid"], "input_ids": r["input_ids"] + think + tail, "near_id": r["near_id"],
                      "far_id": r["far_id"], "forced": end_think not in g, "n_generated": len(g),
                      "parsed": label, "chose_far": None if label is None else label == far_label,
                      "thinking": tok.decode(think, skip_special_tokens=True)})
    recs = []
    order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
    for k in range(0, len(order), 8):
        idx = order[k:k + 8]
        res = forward_y(model, [items[i] for i in idx])
        for j, i in enumerate(idx):
            it = {key: v for key, v in items[i].items() if key not in ("input_ids", "near_id", "far_id")}
            recs.append({**it, "y": float(res["y"][j]), "mass": float(res["mass"][j])})
    with open(out / "S_rows.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    log(f"S done: {len(recs)} traces scored")
    del model
    free()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", default="AVGS")
    p.add_argument("--out", default="/workspace/results/imp")
    p.add_argument("--deadline", type=float, default=time.time() + 4 * 3600)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"phases {a.phase}, deadline {time.strftime('%H:%M', time.localtime(a.deadline))}")
    tok = model = None
    if "A" in a.phase:
        tok, model = phase_a(out)
    if "V" in a.phase:
        if model is None:
            tok, model = load(torch.float32)
        phase_v(out, tok, model)
    model = None
    free()
    if "G" in a.phase:
        phase_g(out, a.deadline)
    if "S" in a.phase and (out / "G_traces.jsonl").exists():
        phase_s(out)
    log("all done")


if __name__ == "__main__":
    main()
