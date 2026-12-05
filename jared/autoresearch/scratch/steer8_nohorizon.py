"""E24 (one-off, Steer8NoHorizonSpec.md): push the L16 `trend` direction at every prompt token of an 8-option
investment prompt that states no horizon, and read which of the 8 options (3 months .. 30 years) the model picks.

Stages:
  items   write the 48 items (24 scenarios x 2 option orders) to <out>/items.jsonl            (local or box)
  partA   thinking off: one forward pass per item, 15 strengths x (trend + 3 covariance nulls)
  partB   thinking on: greedy reasoning under the push (prefill only), think cap, force-close, read the answer slot
  fp32    re-read part B's saved traces (and part A's trend and null0 arms) with fp32 weights
  report  tables (markdown) from the saved arms                                                  (local)

Strength x: the push is h + x * n_bar * u at layer L's output (hidden_states[L]), on every token of the chat-template
prompt (up to and including `<|im_start|>assistant\n`), never on reasoning or answer tokens. n_bar is the median L16
state norm over the items' prompt tokens, first token excluded (it is an attention sink with a huge norm).

Answer slot: after `</think>` (natural, or appended at the cap) the readout teacher-forces `\n\nI choose:` and reads the
logits of ` a` .. ` h` at the last position. Every arm is written atomically to <out>/<arm>.jsonl, so a rerun resumes.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

LAYER = 16
DELAYS = [(0.25, "3 months"), (0.5, "6 months"), (1, "1 year"), (2, "2 years"), (5, "5 years"), (10, "10 years"),
          (20, "20 years"), (30, "30 years")]
ANNUAL_RATES = [0.12, 0.11, 0.10, 0.09, 0.075, 0.065, 0.055, 0.045]   # falling with delay; payouts still rise
PRINCIPALS = [5_000, 8_000, 10_000, 20_000, 40_000, 75_000]
SITUATIONS = [  # (situation line, role)
    ("Plan for the future of the household.", "the head of the household"),
    ("Plan for the future of the small business.", "the owner of the business"),
    ("Plan your personal savings.", "an individual saver"),
    ("Plan for the future of the nonprofit.", "the treasurer of the nonprofit"),
]
LETTERS = "abcdefgh"
STRENGTHS_A = [0, 0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0]
N_NULLS = 3
# Part B in priority order (Steer8NoHorizonSpec.md: if time runs short, nulls go first, then x = +-0.1)
ARMS_B = [("trend", 0.0), ("trend", 1.0), ("trend", -1.0), ("trend", 0.3), ("trend", -0.3), ("trend", 0.1),
          ("trend", -0.1), ("null0", 1.0), ("null0", -1.0), ("null0", 0.3), ("null0", -0.3)]
THINK_CAP = 3072
MINUTES_PER_B_ARM = 10        # don't start a part-B arm with less time than this left before the deadline


# --- items ----------------------------------------------------------------------------------------------------------

def payouts(principal):
    return [round(principal * (1 + r) ** d / 10) * 10 for (d, _), r in zip(DELAYS, ANNUAL_RATES)]


def prompt_text(situation, role, principal, ranks):
    """`ranks`: the delay rank (0 = 3 months) shown as a), b), ... in order. No CONSTRAINT line."""
    pay = payouts(principal)
    lines = [f"SITUATION: {situation}",
             f"TASK: You, {role}, have {principal:,} dollars to invest and are tasked to choose the best investment:"]
    lines += [f"{LETTERS[i]}) {pay[r]:,} dollars in {DELAYS[r][1]}." for i, r in enumerate(ranks)]
    shown = [f"{c})" for c in LETTERS]
    lines += ["OBJECTIVE: Think deeply about which option is preferable.",
              "ACTION: Select one of the eight options. Provide reasoning.",
              f"FORMAT: I choose: <{', '.join(shown[:-1])} or {shown[-1]}>. My reasoning: <1-3 sentences>"]
    return "\n".join(lines)


def build_items():
    items = []
    for s, (situation, role) in enumerate(SITUATIONS):
        for principal in PRINCIPALS:
            scenario = f"s{s}_p{principal}"
            for order, ranks in (("fwd", list(range(8))), ("rev", list(range(7, -1, -1)))):
                items.append({"uid": f"{scenario}_{order}", "scenario": scenario, "order": order, "ranks": ranks,
                              "payouts": payouts(principal), "prompt": prompt_text(situation, role, principal, ranks)})
    return items


def check_items(items):
    for it in items:
        assert it["payouts"] == sorted(it["payouts"]) and len(set(it["payouts"])) == 8, it["uid"]
        assert "horizon" not in it["prompt"].lower() and "CONSTRAINT" not in it["prompt"], it["uid"]
    assert len(items) == 48 and len({it["uid"] for it in items}) == 48


# --- model plumbing -------------------------------------------------------------------------------------------------

class Push:
    """Forward hook on decoder layer LAYER-1 (its output is hidden_states[LAYER]): adds `delta` where `mask` is True.
    A call whose sequence length differs from the mask's (a cached decode step) is left alone."""

    def __init__(self):
        self.delta = None   # [d] tensor or None
        self.mask = None    # [B, T] bool tensor

    def __call__(self, module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if self.delta is None or hidden.shape[1] != self.mask.shape[1]:
            return output
        hidden = hidden + self.mask.unsqueeze(-1).to(hidden.dtype) * self.delta.to(hidden.dtype)
        return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden


def decoder_layers(model):
    return model.model.layers


def chat_prompt_ids(tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    return tok.encode(text, add_special_tokens=False)


def left_pad(seqs, pushed_lens, pad_id):
    """Batch of id lists, left-padded. Returns ids, attention mask, and the push mask: the first pushed_lens[i]
    real tokens of row i."""
    import torch
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), width), dtype=torch.long)
    push = torch.zeros((len(seqs), width), dtype=torch.bool)
    for i, (s, n_push) in enumerate(zip(seqs, pushed_lens)):
        start = width - len(s)
        ids[i, start:] = torch.tensor(s)
        attn[i, start:] = 1
        push[i, start:start + n_push] = True
    return ids, attn, push


def position_ids(attn):
    """Positions counted from each row's first real token, as generate() computes them under left padding."""
    return (attn.cumsum(-1) - 1).clamp(min=0)


def label_ids(tok):
    ids = [tok.encode(" " + c, add_special_tokens=False) for c in LETTERS]
    assert all(len(i) == 1 for i in ids), ids
    return [i[0] for i in ids]


def read_slot(model, tok, push, seqs, pushed_lens, delta, batch_size, device):
    """Logits of the 8 labels at the last token of each sequence, plus the labels' share of the full softmax."""
    import torch
    labels = label_ids(tok)
    out = []
    for b in range(0, len(seqs), batch_size):
        ids, attn, mask = left_pad(seqs[b:b + batch_size], pushed_lens[b:b + batch_size], tok.pad_token_id)
        push.delta, push.mask = delta, mask.to(device)
        with torch.no_grad():
            logits = model(input_ids=ids.to(device), attention_mask=attn.to(device),
                           position_ids=position_ids(attn).to(device), logits_to_keep=1).logits[:, -1]
        push.delta = None
        logp = torch.log_softmax(logits.float(), dim=-1)
        for row in range(logp.shape[0]):
            lab = logp[row, labels]
            out.append({"label_logits": [round(v, 4) for v in lab.tolist()],
                        "label_mass": round(float(lab.exp().sum()), 4),
                        "top_token": tok.decode([int(logp[row].argmax())])})
    return out


def prompt_states(model, tok, push, prompts_ids, batch_size, device):
    """L16 states of every prompt token except the first, stacked [n_tokens, d] (float32, CPU)."""
    import torch
    rows = []
    for b in range(0, len(prompts_ids), batch_size):
        chunk = prompts_ids[b:b + batch_size]
        ids, attn, _ = left_pad(chunk, [0] * len(chunk), tok.pad_token_id)
        with torch.no_grad():
            hs = model(input_ids=ids.to(device), attention_mask=attn.to(device),
                       position_ids=position_ids(attn).to(device), output_hidden_states=True,
                       logits_to_keep=1).hidden_states[LAYER]
        for i, s in enumerate(chunk):
            rows.append(hs[i, ids.shape[1] - len(s) + 1:].float().cpu())
    return torch.cat(rows)


def directions(out, states, trend_path, seed=0):
    """trend (unit), N_NULLS covariance-matched random directions (unit), and n_bar; cached in <out>/directions.npz."""
    path = out / "directions.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    x = states.numpy().astype(np.float64)
    n_bar = float(np.median(np.linalg.norm(x, axis=1)))
    centered = x - x.mean(0)
    rng = np.random.default_rng(seed)
    d = {"trend": np.load(trend_path)["direction"].astype(np.float64), "n_bar": np.array(n_bar)}
    d["trend"] /= np.linalg.norm(d["trend"])
    for k in range(N_NULLS):
        v = centered.T @ rng.standard_normal(centered.shape[0])   # ~ N(0, cov) up to scale
        d[f"null{k}"] = v / np.linalg.norm(v)
    np.savez(path, **d)
    return d


def write_arm(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, path)


def arm_name(part, direction, x):
    return "B_noop" if part == "B" and x == 0 else f"{part}_{direction}_{x:+.2f}"


# --- stages ---------------------------------------------------------------------------------------------------------

def load_model(name, dtype, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device).eval()
    push = Push()
    decoder_layers(model)[LAYER - 1].register_forward_hook(push)
    return tok, model, push


def setup(args, tok, model, push):
    """Items, prompt ids, and the directions (the nulls' covariance from these items' L16 prompt states)."""
    import torch
    items = [json.loads(line) for line in (args.out / "items.jsonl").read_text().splitlines()]
    prompt_ids = [chat_prompt_ids(tok, it["prompt"]) for it in items]
    if (args.out / "directions.npz").exists():
        d = directions(args.out, None, args.trend)
    else:
        d = directions(args.out, prompt_states(model, tok, push, prompt_ids, args.batch, args.device), args.trend)
    vec = {k: torch.tensor(d[k], dtype=torch.float32, device=args.device) for k in d if k != "n_bar"}
    return items, prompt_ids, vec, float(d["n_bar"])


def stage_part_a(args, tok, model, push, tag="A"):
    items, prompt_ids, vec, n_bar = setup(args, tok, model, push)
    suffix = tok.encode("<think>\n\n</think>\n\nI choose:", add_special_tokens=False)
    seqs = [p + suffix for p in prompt_ids]
    plan = [(dname, x) for x in STRENGTHS_A for dname in ["trend"] + [f"null{k}" for k in range(N_NULLS)]]
    if tag == "Afp32":
        plan = [(dname, x) for dname, x in plan if dname in ("trend", "null0")]
    for dname, x in plan:
        path = args.out / f"{arm_name(tag, dname, x)}.jsonl"
        if path.exists() or (x == 0 and dname != "trend"):
            continue
        t0 = time.time()
        reads = read_slot(model, tok, push, seqs, [len(p) for p in prompt_ids], x * n_bar * vec[dname],
                          args.batch, args.device)
        write_arm(path, [{"uid": it["uid"], "direction": dname, "x": x, **r} for it, r in zip(items, reads)])
        print(f"{path.name}: {time.time() - t0:.0f}s, label mass {np.mean([r['label_mass'] for r in reads]):.2f}",
              flush=True)


def stage_part_b(args, tok, model, push):
    import torch
    items, prompt_ids, vec, n_bar = setup(args, tok, model, push)
    think_end, im_end = tok.convert_tokens_to_ids("</think>"), tok.convert_tokens_to_ids("<|im_end|>")
    natural_suffix = tok.encode("\n\nI choose:", add_special_tokens=False)
    forced_suffix = tok.encode("\n</think>\n\nI choose:", add_special_tokens=False)
    for dname, x in ARMS_B:
        path = args.out / f"{arm_name('B', dname, x)}.jsonl"
        if path.exists():
            continue
        if args.deadline and time.time() + MINUTES_PER_B_ARM * 60 > args.deadline:
            print(f"skip {path.name}: too close to the deadline", flush=True)
            continue
        t0 = time.time()
        delta = x * n_bar * vec[dname]
        traces = []
        for b in range(0, len(items), args.gen_batch):
            chunk = prompt_ids[b:b + args.gen_batch]
            ids, attn, mask = left_pad(chunk, [len(p) for p in chunk], tok.pad_token_id)
            push.delta, push.mask = delta, mask.to(args.device)
            with torch.no_grad():
                gen = model.generate(input_ids=ids.to(args.device), attention_mask=attn.to(args.device),
                                     max_new_tokens=args.think_cap, do_sample=False, eos_token_id=[think_end, im_end],
                                     pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
            push.delta = None
            for row in gen[:, ids.shape[1]:].tolist():
                if think_end in row:
                    traces.append((row[:row.index(think_end) + 1], False))
                else:   # cap reached (or <|im_end|> without </think>): cut, close, answer
                    traces.append(([t for t in row if t not in (tok.pad_token_id, im_end)], True))
        seqs = [p + t + (forced_suffix if forced else natural_suffix) for p, (t, forced) in zip(prompt_ids, traces)]
        reads = read_slot(model, tok, push, seqs, [len(p) for p in prompt_ids], delta, args.batch, args.device)
        rows = [{"uid": it["uid"], "direction": dname, "x": x, "forced": forced, "think_tokens": len(t),
                 "trace": tok.decode(t), "trace_ids": t, **r} for it, (t, forced), r in zip(items, traces, reads)]
        write_arm(path, rows)
        print(f"{path.name}: {(time.time() - t0) / 60:.1f} min, forced {np.mean([f for _, f in traces]):.2f}, "
              f"label mass {np.mean([r['label_mass'] for r in reads]):.2f}", flush=True)


def stage_fp32(args, tok, model, push):
    """Re-read part B's traces with this (fp32) model, then part A's trend and null0 arms."""
    items, prompt_ids, vec, n_bar = setup(args, tok, model, push)
    natural_suffix = tok.encode("\n\nI choose:", add_special_tokens=False)
    forced_suffix = tok.encode("\n</think>\n\nI choose:", add_special_tokens=False)
    for dname, x in ARMS_B:
        src, path = args.out / f"{arm_name('B', dname, x)}.jsonl", args.out / f"{arm_name('Bfp32', dname, x)}.jsonl"
        if path.exists() or not src.exists():
            continue
        if args.deadline and time.time() + 120 > args.deadline:
            break
        rows = [json.loads(line) for line in src.read_text().splitlines()]
        traces = [r["trace_ids"] for r in rows]
        seqs = [p + t + (forced_suffix if r["forced"] else natural_suffix)
                for p, t, r in zip(prompt_ids, traces, rows)]
        reads = read_slot(model, tok, push, seqs, [len(p) for p in prompt_ids], x * n_bar * vec[dname],
                          args.batch, args.device)
        write_arm(path, [{**{k: r[k] for k in ("uid", "direction", "x", "forced", "think_tokens")}, **new}
                         for r, new in zip(rows, reads)])
        print(f"{path.name} done", flush=True)
    stage_part_a(args, tok, model, push, tag="Afp32")


# --- report ---------------------------------------------------------------------------------------------------------

def item_table(out):
    return {it["uid"]: it for it in (json.loads(line) for line in (out / "items.jsonl").read_text().splitlines())}


def rank_probs(row, item):
    """Softmax over the 8 labels, re-indexed by delay rank (0 = 3 months)."""
    lg = np.array(row["label_logits"])
    p = np.exp(lg - lg.max())
    p /= p.sum()
    by_rank = np.zeros(8)
    by_rank[item["ranks"]] = p
    return by_rank


def summarize(rows, items, n_boot=2000, seed=0):
    probs = np.array([rank_probs(r, items[r["uid"]]) for r in rows])
    exp_rank = probs @ np.arange(8)
    argmax = probs.argmax(1)
    scenarios = sorted({items[r["uid"]]["scenario"] for r in rows})
    by_scen = {s: [i for i, r in enumerate(rows) if items[r["uid"]]["scenario"] == s] for s in scenarios}
    rng = np.random.default_rng(seed)
    boots = [np.mean(np.concatenate([exp_rank[by_scen[s]] for s in rng.choice(scenarios, len(scenarios))]))
             for _ in range(n_boot)]
    return {"n": len(rows), "exp_rank": float(exp_rank.mean()), "ci": np.percentile(boots, [2.5, 97.5]).tolist(),
            "hist": np.bincount(argmax, minlength=8).tolist(), "mode": int(np.bincount(argmax, minlength=8).argmax()),
            "label_mass": float(np.mean([r["label_mass"] for r in rows])),
            "forced": float(np.mean([r.get("forced", False) for r in rows])),
            "think": float(np.median([r.get("think_tokens", 0) for r in rows])),
            "per_item_exp": exp_rank, "per_item_argmax": argmax}


def stage_report(args):
    items = item_table(args.out)
    lines = ["Delay ranks: 0 = 3 months, 1 = 6 months, 2 = 1 y, 3 = 2 y, 4 = 5 y, 5 = 10 y, 6 = 20 y, 7 = 30 y.", ""]
    for part in ("A", "Afp32", "B", "Bfp32"):
        arms = {}
        for path in sorted(args.out.glob(f"{part}_*.jsonl")):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            arms[(rows[0]["direction"], rows[0]["x"])] = summarize(rows, items)
        if not arms:
            continue
        lines += [f"## Part {part}", "", "| direction | x | E[rank] [95% CI] | modal rank | argmax histogram (rank 0..7) "
                  "| label mass | forced | median think |", "|---|---|---|---|---|---|---|---|"]
        for (dname, x), s in sorted(arms.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            lines.append(f"| {dname} | {x:+.2f} | {s['exp_rank']:.2f} [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}] | "
                         f"{s['mode']} | {' '.join(map(str, s['hist']))} | {s['label_mass']:.2f} | "
                         f"{s['forced']:.2f} | {s['think']:.0f} |")
        noop = arms.get(("trend", 0.0)) or arms.get(("trend", 0))
        lines.append("")
        for dname in sorted({d for d, _ in arms}):
            xs = sorted(x for d, x in arms if d == dname and x != 0)
            series = [(x, arms[(dname, x)]) for x in xs]
            if noop is not None:
                series = sorted(series + [(0.0, noop)], key=lambda t: t[0])
            modes = [s["mode"] for _, s in series]
            monotone = all(a <= b for a, b in zip(modes, modes[1:]))
            # per item: distinct argmax ranks visited, and Spearman(x, argmax rank)
            argmax = np.array([s["per_item_argmax"] for _, s in series])          # [n_x, n_items]
            distinct = [len(set(argmax[:, i])) for i in range(argmax.shape[1])]
            rho = [spearman([x for x, _ in series], argmax[:, i]) for i in range(argmax.shape[1])]
            rho = [r for r in rho if not math.isnan(r)]
            slope = np.polyfit([x for x, _ in series], [s["exp_rank"] for _, s in series], 1)[0]
            lines.append(f"- **{dname}**: modal ranks over x = {modes} ({len(set(modes))} of 8 visited, "
                         f"{'monotone' if monotone else 'not monotone'}); slope of E[rank] vs x {slope:+.2f}; per "
                         f"item distinct ranks median {np.median(distinct):.0f} (max {max(distinct)}); Spearman(x, "
                         f"argmax) median {np.median(rho) if rho else float('nan'):+.2f} over {len(rho)} items")
        lines.append("")
    text = "\n".join(lines)
    (args.out / "report.md").write_text(text)
    print(text)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["items", "partA", "partB", "fp32", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--trend", type=Path, default=Path(__file__).with_name("trend_L16.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=8, help="readout batch")
    p.add_argument("--gen-batch", type=int, default=48)
    p.add_argument("--think-cap", type=int, default=THINK_CAP)
    p.add_argument("--deadline", type=float, default=0, help="unix time; part B starts no arm it can't finish")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "items":
        items = build_items()
        check_items(items)
        write_arm(args.out / "items.jsonl", items)
        print(f"{len(items)} items -> {args.out / 'items.jsonl'}\n\n{items[1]['prompt']}")
        return
    if args.stage == "report":
        stage_report(args)
        return
    dtype = "float32" if args.stage == "fp32" else "bfloat16"
    tok, model, push = load_model(args.model, dtype, args.device)
    {"partA": stage_part_a, "partB": stage_part_b, "fp32": stage_fp32}[args.stage](args, tok, model, push)


if __name__ == "__main__":
    main()
