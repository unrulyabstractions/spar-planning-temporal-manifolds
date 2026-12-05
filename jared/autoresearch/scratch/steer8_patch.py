"""E25 (Steer8PatchSpec.md): 8-option investment prompts that state a horizon. At layer 16, from the horizon's unit
token through the readout token, patch a donor's states (full, in a k-dim horizon subspace, or in random subspaces), or
steer along the fitted horizon curve mu(t) (curve, full-rank curve, straight line), and read which of the 8 options
(3 months .. 30 years) the model picks.

Stages:
  items   768 items: E24's 48 (24 scenarios x 2 option orders) x 16 stated horizons      (local or box)
  partA   thinking off, forward passes: behaviour map (and L16 states), curve fit on the fit split, then the arms
  partB   thinking on: greedy reasoning with the edit on the prompt (prefill), think cap, force-close, answer slot
  report  tables and a figure from the saved arms                                          (local)

Every edit is an additive block [n_edit, d] at the edited positions. That works because the recipient's own L16 states
at those positions don't depend on the edit (all edits act on the same layer's output), so a donor patch is
h_r + (h_d - h_r) with both states taken from the unedited map pass.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import steer8_nohorizon as s8

LAYER = s8.LAYER   # 16
HORIZONS = [(4 / 12, "4 months"), (5 / 12, "5 months"), (8 / 12, "8 months"), (10 / 12, "10 months"),
            (15 / 12, "15 months"), (20 / 12, "20 months"), (3, "3 years"), (4, "4 years"), (6, "6 years"),
            (8, "8 years"), (12, "12 years"), (15, "15 years"), (22, "22 years"), (25, "25 years"),
            (35, "35 years"), (40, "40 years")]   # two per interval between the option delays; index // 2 = interval
T = [math.log10(years) for years, _ in HORIZONS]
PATCH_HORIZONS = list(range(0, 16, 2))         # first horizon of each interval: patch donors and recipients
STEER_RECIPIENTS = [0, 6, 14]                  # 4 months, 3 years, 35 years
STEER_GRID = np.linspace(T[0], T[-1], 22).tolist()
TEST_PRINCIPALS = {8_000, 20_000, 75_000}      # the other three principals are the fit split
B_PRINCIPALS = {8_000, 75_000}                 # part B: 8 test scenarios x 2 orders
B_RECIPIENTS = [0, 14]                         # 4 months, 35 years
K_MAX = 8
SUB_NULLS = 5
STEER_NULLS = 3
CONSTRAINT = "CONSTRAINT: You must select the option that provides the greatest benefit for this time horizon: {}."
SUFFIX_A = "<think>\n\n</think>\n\nI choose:"
THINK_CAP = 2048
MINUTES_PER_B_ARM = 20          # a 224-case arm is ~4 batches of 64 at ~4 min each (E24 pace)


# --- items ----------------------------------------------------------------------------------------------------------

def correct_rank(h):
    """Rank of the largest payout that arrives within horizon h (payouts rise with delay)."""
    years = HORIZONS[h][0]
    return max(r for r, (delay, _) in enumerate(s8.DELAYS) if delay <= years)


def with_horizon(prompt, horizon_text):
    lines = prompt.split("\n")
    action = next(i for i, line in enumerate(lines) if line.startswith("ACTION:"))
    return "\n".join(lines[:action] + [CONSTRAINT.format(horizon_text)] + lines[action:])


def build_items():
    items = []
    for base in s8.build_items():
        principal = int(base["scenario"].split("_p")[1])
        for h, (_, text) in enumerate(HORIZONS):
            items.append({"uid": f"{base['uid']}_h{h:02d}", "base": base["uid"], "scenario": base["scenario"],
                          "order": base["order"], "ranks": base["ranks"], "payouts": base["payouts"], "h": h,
                          "horizon": text, "t": T[h], "correct_rank": correct_rank(h),
                          "split": "test" if principal in TEST_PRINCIPALS else "fit",
                          "part_b": principal in B_PRINCIPALS, "prompt": with_horizon(base["prompt"], text)})
    return items


def check_items(items):
    assert len(items) == 768 and len({it["uid"] for it in items}) == 768
    assert [correct_rank(h) for h in range(16)] == [h // 2 for h in range(16)]
    for it in items:
        lines = it["prompt"].split("\n")
        assert lines.index(CONSTRAINT.format(it["horizon"])) == lines.index(next(
            line for line in lines if line.startswith("ACTION:"))) - 1, it["uid"]
    assert sum(it["split"] == "test" for it in items) == 384
    assert sum(it["part_b"] for it in items) == 16 * 16


def load_items(out):
    return [json.loads(line) for line in (out / "items.jsonl").read_text().splitlines()]


# --- edited positions -----------------------------------------------------------------------------------------------

def prompt_ids_and_span(tok, item):
    """Chat-template ids of the prompt, and how many of its last tokens are edited: the horizon's unit token through
    `<|im_start|>assistant\\n`."""
    text = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    unit_end = text.index(f"time horizon: {item['horizon']}.") + len(f"time horizon: {item['horizon']}") - 1
    unit_tok = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a <= unit_end < b)
    return enc["input_ids"], len(enc["input_ids"]) - unit_tok


def edit_layout(tok, items):
    """Prompt ids per item, and n_prompt_edit, the number of edited prompt tokens, which must be the same for every item
    (the text after the horizon is), so edited position j is the same token in every prompt."""
    ids, spans = zip(*(prompt_ids_and_span(tok, it) for it in items))
    assert len(set(spans)) == 1, f"edited span differs across items: {sorted(set(spans))}"
    n = spans[0]
    tails = {tuple(p[-(n - 1):]) for p in ids}
    assert len(tails) == 1, "the tokens after the horizon's unit token differ across items"
    for p, it in zip(ids, items):
        unit = tok.decode([p[-n]])
        assert ("month" in unit) == ("month" in it["horizon"]) and ("year" in unit) == ("year" in it["horizon"]), unit
    return list(ids), n


# --- model plumbing -------------------------------------------------------------------------------------------------

class Layer16:
    """Forward hook on decoder layer LAYER-1 (its output is hidden_states[LAYER]).

    delta [B, T, d] (float32) is added when the call's [B, T] matches it: the prefill, or a full readout pass. A cached
    decode step (T = 1) is left alone. capture = n keeps the call's last n positions (before the edit)."""

    def __init__(self):
        self.delta = None
        self.capture = 0
        self.captured = None

    def __call__(self, module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if self.capture:
            self.captured = hidden[:, -self.capture:].detach()
        if self.delta is None or tuple(hidden.shape[:2]) != tuple(self.delta.shape[:2]):
            return output
        hidden = (hidden.float() + self.delta).to(hidden.dtype)
        return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden


def load_model(name, dtype, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device).eval()
    hook = Layer16()
    s8.decoder_layers(model)[LAYER - 1].register_forward_hook(hook)
    return tok, model, hook


def build_delta(width, lens, starts, blocks, hidden_size, device):
    """[B, width, d] zeros, with blocks[i] placed at positions starts[i].. of row i (left padding: row i starts at
    column width - lens[i])."""
    import torch
    delta = torch.zeros(len(lens), width, hidden_size, device=device)
    for i, (n_tok, start, block) in enumerate(zip(lens, starts, blocks)):
        if block is not None:
            col = width - n_tok + start
            delta[i, col:col + block.shape[0]] = block
    return delta


def read_batch(model, tok, hook, seqs, starts, blocks, device, capture=0):
    """The 8 label logits at each sequence's last token, with blocks[i] added at positions starts[i].. of row i."""
    import torch
    ids, attn, _ = s8.left_pad(seqs, [0] * len(seqs), tok.pad_token_id)
    lens = [len(s) for s in seqs]
    hook.delta = (build_delta(ids.shape[1], lens, starts, blocks, model.config.hidden_size, device)
                  if any(b is not None for b in blocks) else None)
    hook.capture = capture
    with torch.no_grad():
        logits = model(input_ids=ids.to(device), attention_mask=attn.to(device),
                       position_ids=s8.position_ids(attn).to(device), logits_to_keep=1).logits[:, -1]
    hook.delta, hook.capture = None, 0
    logp = torch.log_softmax(logits.float(), dim=-1)
    labels = s8.label_ids(tok)
    reads = [{"label_logits": [round(v, 4) for v in logp[row, labels].tolist()],
              "label_mass": round(float(logp[row, labels].exp().sum()), 4),
              "top_token": tok.decode([int(logp[row].argmax())])} for row in range(logp.shape[0])]
    return reads, hook.captured


# --- the curve fit and the edits --------------------------------------------------------------------------------------

def project(basis, x):
    """Per-position projection of x [n, d] onto the rows of basis [n, k, d] (orthonormal rows)."""
    import torch
    return torch.einsum("jkd,jk->jd", basis, torch.einsum("jkd,jd->jk", basis, x))


def fit_curve(states, items, seed=0):
    """From the fit split's states [N, n, d]: mu [16, n, d] (mean state per horizon), the horizon subspace Q [n, K_MAX, d]
    (top PCs of the 16 means at each position), beta [n, d] (least-squares slope of state on t), random K=4 subspaces
    [SUB_NULLS, n, 4, d] and random unit directions [STEER_NULLS, n, d], both drawn from the states' covariance."""
    import torch
    fit = [i for i, it in enumerate(items) if it["split"] == "fit"]
    by_h = [[i for i in fit if items[i]["h"] == h] for h in range(16)]
    mu = torch.stack([states[idx].float().mean(0) for idx in by_h])
    t = torch.tensor(T, device=mu.device)
    tc = t - t.mean()
    beta = torch.einsum("h,hjd->jd", tc, mu - mu.mean(0)) / (tc ** 2).sum()
    _, sing, vh = torch.linalg.svd((mu - mu.mean(0)).permute(1, 0, 2), full_matrices=False)   # [n, 16, d]
    explained = (sing ** 2).cumsum(-1) / (sing ** 2).sum(-1, keepdim=True)
    x = states[fit].float()
    x = x - x.mean(0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sub_nulls = []
    for _ in range(SUB_NULLS):
        g = torch.randn(len(fit), 4, generator=gen).to(x.device)
        q, _ = torch.linalg.qr(torch.einsum("ijd,ik->jdk", x, g))      # [n, d, 4], orthonormal columns
        sub_nulls.append(q.transpose(1, 2))
    dirs = []
    for _ in range(STEER_NULLS):
        v = torch.einsum("ijd,i->jd", x, torch.randn(len(fit), generator=gen).to(x.device))
        dirs.append(v / v.norm(dim=-1, keepdim=True))
    return {"mu": mu, "Q": vh[:, :K_MAX].contiguous(), "beta": beta, "sub_nulls": torch.stack(sub_nulls),
            "steer_dirs": torch.stack(dirs), "explained": explained[:, :K_MAX]}


def curve_at(mu, t_star):
    """mu interpolated linearly in t between the 16 fitted horizons (piecewise linear, bends at the grid points)."""
    i = int(np.clip(np.searchsorted(T, t_star) - 1, 0, len(T) - 2))
    w = (t_star - T[i]) / (T[i + 1] - T[i])
    return (1 - w) * mu[i] + w * mu[i + 1]


def edit_block(kind, case, states, fit):
    """The block [n, d] that `kind` adds to the recipient case["rec"] (an item index)."""
    rec_h = case["r"]
    if kind == "none":
        return None
    if kind.startswith("patch") or kind.startswith("complement") or kind.startswith("subnull"):
        diff = states[case["don"]].float() - states[case["rec"]].float()
        if kind == "patch_full":
            return diff
        if kind.startswith("patch_k"):
            return project(fit["Q"][:, :int(kind[len("patch_k"):])], diff)
        if kind == "complement_k4":
            return diff - project(fit["Q"][:, :4], diff)
        return project(fit["sub_nulls"][int(kind[len("subnull"):])], diff)
    t_star = case["t_star"]
    curve_full = curve_at(fit["mu"], t_star) - fit["mu"][rec_h]
    if kind == "curve_full":
        return curve_full
    if kind == "curve_k4":
        return project(fit["Q"][:, :4], curve_full)
    if kind == "linear":
        return (t_star - T[rec_h]) * fit["beta"]
    if kind.startswith("steernull"):     # steernull<k> (norm of curve_full) or steernull<k>:<arm> (norm of that arm)
        name, _, matched = kind.partition(":")
        ref = edit_block(matched, case, states, fit) if matched else curve_full
        return fit["steer_dirs"][int(name[len("steernull"):])] * ref.norm(dim=-1, keepdim=True)
    raise ValueError(kind)


def patch_cases(items, index, recipients, donors, bases):
    return [{"uid": items[index[(b, r)]]["uid"], "base": b, "r": r, "d": d, "rec": index[(b, r)],
             "don": index[(b, d)]} for b in bases for r in recipients for d in donors]


def steer_cases(items, index, recipients, grid, bases):
    return [{"uid": items[index[(b, r)]]["uid"], "base": b, "r": r, "t_star": round(t, 6), "rec": index[(b, r)]}
            for b in bases for r in recipients for t in grid]


def plan_a(items, index):
    test_bases = sorted({it["base"] for it in items if it["split"] == "test"})
    patch = patch_cases(items, index, PATCH_HORIZONS, PATCH_HORIZONS, test_bases)
    steer = steer_cases(items, index, STEER_RECIPIENTS, STEER_GRID, test_bases)
    # priority order: the deadline skips what is left (Steer8PatchSpec.md "Overrun order")
    return ([("patch_full", patch), ("patch_k4", patch), ("curve_k4", steer), ("curve_full", steer), ("linear", steer)]
            + [(f"subnull{k}", patch) for k in range(SUB_NULLS)] + [("steernull0", steer), ("complement_k4", patch)]
            + [(f"steernull{k}", steer) for k in range(1, STEER_NULLS)] + [("patch_k2", patch), ("patch_k8", patch)])


def write_rows(path, cases, reads, extra):
    keep = ("uid", "base", "r", "d", "t_star")
    s8.write_arm(path, [{**{k: c[k] for k in keep if k in c}, **extra, **r} for c, r in zip(cases, reads)])


# --- stages ---------------------------------------------------------------------------------------------------------

def setup(args, tok, model, hook):
    """Items, prompt ids, the edit length, the map's L16 states [768, n_edit, d] and the curve fit (cached)."""
    import torch
    items = load_items(args.out)
    prompt_ids, n_prompt_edit = edit_layout(tok, items)
    suffix = tok.encode(SUFFIX_A, add_special_tokens=False)
    n_edit = n_prompt_edit + len(suffix)
    seqs = [p + suffix for p in prompt_ids]
    cache = args.cache / "states_fit.pt"
    map_path = args.out / "A_map.jsonl"
    if cache.exists() and map_path.exists():
        saved = torch.load(cache, map_location=args.device)
        return items, prompt_ids, seqs, n_prompt_edit, n_edit, saved["states"], saved["fit"]
    reads, states = [], []
    for b in range(0, len(items), args.batch):
        r, cap = read_batch(model, tok, hook, seqs[b:b + args.batch], [0] * len(seqs[b:b + args.batch]),
                            [None] * len(seqs[b:b + args.batch]), args.device, capture=n_edit)
        reads += r
        states.append(cap.clone())   # the model dtype (bf16 on the box)
    states = torch.cat(states)
    fit = fit_curve(states, items)
    args.cache.mkdir(parents=True, exist_ok=True)
    torch.save({"states": states, "fit": fit}, cache)
    s8.write_arm(map_path, [{"uid": it["uid"], "base": it["base"], "r": it["h"], **r} for it, r in zip(items, reads)])
    s8.write_arm(args.out / "fit_explained.jsonl",
                 [{"k": k + 1, "mean_explained": round(float(fit["explained"][:, k].mean()), 4)}
                  for k in range(K_MAX)])
    print(f"map: {len(items)} items, edited span {n_edit} tokens ({n_prompt_edit} in the prompt), "
          f"label mass {np.mean([r['label_mass'] for r in reads]):.2f}", flush=True)
    return items, prompt_ids, seqs, n_prompt_edit, n_edit, states, fit


def stage_part_a(args, tok, model, hook):
    items, _, seqs, _, n_edit, states, fit = setup(args, tok, model, hook)
    index = {(it["base"], it["h"]): i for i, it in enumerate(items)}
    for kind, cases in plan_a(items, index):
        path = args.out / f"A_{kind}.jsonl"
        if path.exists():
            continue
        if args.deadline and time.time() + 300 > args.deadline:
            print(f"skip {path.name}: too close to the deadline", flush=True)
            continue
        cases = cases[:args.max_cases] if args.max_cases else cases
        t0, reads, norms = time.time(), [], []
        for b in range(0, len(cases), args.batch):
            chunk = cases[b:b + args.batch]
            blocks = [edit_block(kind, c, states, fit) for c in chunk]
            norms += [round(float(x.norm(dim=-1).mean()), 3) for x in blocks]
            r, _ = read_batch(model, tok, hook, [seqs[c["rec"]] for c in chunk],
                              [len(seqs[c["rec"]]) - n_edit for c in chunk], blocks, args.device)
            reads += r
        reads = [{**r, "edit_norm": n} for r, n in zip(reads, norms)]
        write_rows(path, cases, reads, {"arm": kind})
        print(f"{path.name}: {len(cases)} cases, {time.time() - t0:.0f}s, label mass "
              f"{np.mean([r['label_mass'] for r in reads]):.2f}", flush=True)


def summary_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def best_steer(out, items_by_uid):
    """Steer8PatchSpec.md part B: the largest slope of E[rank] on t* among curve_k4 / curve_full / linear whose mean label
    mass stays >= 0.5 at every t*; curve_k4 if none passes."""
    best, best_slope = "curve_k4", -np.inf
    for arm in ("curve_k4", "curve_full", "linear"):
        path = out / f"A_{arm}.jsonl"
        if not path.exists():
            continue
        rows = summary_rows(path)
        mass_by_t = {}
        for r in rows:
            mass_by_t.setdefault(r["t_star"], []).append(r["label_mass"])
        if min(np.mean(v) for v in mass_by_t.values()) < 0.5:
            continue
        slope = np.polyfit([r["t_star"] for r in rows], [exp_rank(r, items_by_uid) for r in rows], 1)[0]
        if slope > best_slope:
            best, best_slope = arm, slope
    return best


def stage_part_b(args, tok, model, hook):
    import torch
    items, prompt_ids, _, n_prompt_edit, _, states, fit = setup(args, tok, model, hook)
    index = {(it["base"], it["h"]): i for i, it in enumerate(items)}
    by_uid = {it["uid"]: it for it in items}
    bases = sorted({it["base"] for it in items if it["part_b"]})
    steer = best_steer(args.out, by_uid)
    t_grid = [T[h] for h in PATCH_HORIZONS]
    patch = [c for c in patch_cases(items, index, B_RECIPIENTS, PATCH_HORIZONS, bases) if c["d"] != c["r"]]
    steer_c = [c for c in steer_cases(items, index, B_RECIPIENTS, t_grid, bases) if abs(c["t_star"] - T[c["r"]]) > 1e-6]
    plan = [("map", "none", [{"uid": items[index[(b, h)]]["uid"], "base": b, "r": h, "rec": index[(b, h)]}
                             for b in bases for h in PATCH_HORIZONS]),
            ("patch_full", "patch_full", patch), (f"steer_{steer}", steer, steer_c), ("patch_k4", "patch_k4", patch),
            (f"steernull0_{steer}", f"steernull0:{steer}", steer_c)]
    think_end, im_end = tok.convert_tokens_to_ids("</think>"), tok.convert_tokens_to_ids("<|im_end|>")
    natural_suffix = tok.encode("\n\nI choose:", add_special_tokens=False)
    forced_suffix = tok.encode("\n</think>\n\nI choose:", add_special_tokens=False)
    for name, kind, cases in plan:
        path = args.out / f"B_{name}.jsonl"
        if path.exists():
            continue
        if args.deadline and time.time() + MINUTES_PER_B_ARM * 60 > args.deadline:
            print(f"skip {path.name}: too close to the deadline", flush=True)
            continue
        cases = cases[:args.max_cases] if args.max_cases else cases
        t0, rows = time.time(), []
        for b in range(0, len(cases), args.gen_batch):
            chunk = cases[b:b + args.gen_batch]
            prompts = [prompt_ids[c["rec"]] for c in chunk]
            full = [edit_block(kind, c, states, fit) for c in chunk]
            blocks = [None if x is None else x[:n_prompt_edit] for x in full]   # the prompt's part of the span
            starts = [len(p) - n_prompt_edit for p in prompts]
            ids, attn, _ = s8.left_pad(prompts, [0] * len(prompts), tok.pad_token_id)
            hook.delta = (build_delta(ids.shape[1], [len(p) for p in prompts], starts, blocks,
                                      model.config.hidden_size, args.device)
                          if any(x is not None for x in blocks) else None)
            with torch.no_grad():
                gen = model.generate(input_ids=ids.to(args.device), attention_mask=attn.to(args.device),
                                     max_new_tokens=args.think_cap, do_sample=False, eos_token_id=[think_end, im_end],
                                     pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
            hook.delta = None
            traces = []
            for row in gen[:, ids.shape[1]:].tolist():
                if think_end in row:
                    traces.append((row[:row.index(think_end) + 1], False))
                else:   # cap reached (or <|im_end|> without </think>): cut, close, answer
                    traces.append(([t for t in row if t not in (tok.pad_token_id, im_end)], True))
            seqs = [p + t + (forced_suffix if forced else natural_suffix) for p, (t, forced) in zip(prompts, traces)]
            reads = []
            for rb in range(0, len(seqs), args.batch):
                r, _ = read_batch(model, tok, hook, seqs[rb:rb + args.batch], starts[rb:rb + args.batch],
                                  blocks[rb:rb + args.batch], args.device)
                reads += r
            rows += [{**r, "forced": forced, "think_tokens": len(t), "trace": tok.decode(t)}
                     for r, (t, forced) in zip(reads, traces)]
        write_rows(path, cases, rows, {"arm": kind})
        print(f"{path.name}: {len(cases)} cases, {(time.time() - t0) / 60:.1f} min, forced "
              f"{np.mean([r['forced'] for r in rows]):.2f}, label mass {np.mean([r['label_mass'] for r in rows]):.2f}",
              flush=True)


# --- report ---------------------------------------------------------------------------------------------------------

def exp_rank(row, items_by_uid):
    return float(s8.rank_probs(row, items_by_uid[row["uid"]]) @ np.arange(8))


def argmax_rank(row, items_by_uid):
    return int(s8.rank_probs(row, items_by_uid[row["uid"]]).argmax())


def scenario_of(base):
    return base.rsplit("_", 1)[0]


def group_slopes(rows, x_of, items_by_uid):
    """Slope of E[rank] on x within each (base, recipient), then mean, and a 95% bootstrap CI over scenarios."""
    groups = {}
    for r in rows:
        groups.setdefault((r["base"], r["r"]), []).append((x_of(r), exp_rank(r, items_by_uid)))
    per_scen = {}
    for (base, _), pts in groups.items():
        xs, ys = zip(*pts)
        if np.ptp(xs) > 0:
            per_scen.setdefault(scenario_of(base), []).append(np.polyfit(xs, ys, 1)[0])
    scen = sorted(per_scen)
    vals = np.array([np.mean(per_scen[s]) for s in scen])
    rng = np.random.default_rng(0)
    boots = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(2000)]
    return float(vals.mean()), np.percentile(boots, [2.5, 97.5]).tolist()


def modal(argmaxes):
    return int(np.bincount(argmaxes, minlength=8).argmax())


def stage_report(args):
    items = load_items(args.out)
    by_uid = {it["uid"]: it for it in items}
    t_of_h = dict(enumerate(T))
    lines = ["# E25 report", "", "Delay ranks: 0 = 3 m, 1 = 6 m, 2 = 1 y, 3 = 2 y, 4 = 5 y, 5 = 10 y, 6 = 20 y, 7 = 30 y. "
             "E[rank] = expected delay rank under the softmax over the 8 labels.", ""]
    fig_series = {}
    for part in ("A", "B"):
        map_path = args.out / f"{part}_map.jsonl"
        if not map_path.exists():
            continue
        map_rows = summary_rows(map_path)
        map_argmax = {(r["base"], r["r"]): argmax_rank(r, by_uid) for r in map_rows}
        map_exp = {(r["base"], r["r"]): exp_rank(r, by_uid) for r in map_rows}
        lines += [f"## Part {part}: {'thinking off' if part == 'A' else 'thinking on'}", "",
                  "### Behaviour map (no edit)", "",
                  "| h | horizon | correct | E[rank] all | fwd | rev | modal | % argmax correct | label mass |"
                  + (" forced | median think |" if part == "B" else ""),
                  "|---|---|---|---|---|---|---|---|---|" + ("---|---|" if part == "B" else "")]
        interval_mean, interval_modal = {}, {}
        for h in sorted({r["r"] for r in map_rows}):
            rows = [r for r in map_rows if r["r"] == h]
            e = [exp_rank(r, by_uid) for r in rows]
            a = np.array([argmax_rank(r, by_uid) for r in rows])
            fwd = np.mean([x for x, r in zip(e, rows) if by_uid[r["uid"]]["order"] == "fwd"])
            rev = np.mean([x for x, r in zip(e, rows) if by_uid[r["uid"]]["order"] == "rev"])
            interval_mean.setdefault(h // 2, []).extend(e)
            interval_modal.setdefault(h // 2, []).extend(a.tolist())
            line = (f"| {h} | {HORIZONS[h][1]} | {h // 2} | {np.mean(e):.2f} | {fwd:.2f} | {rev:.2f} | {modal(a)} | "
                    f"{np.mean(a == h // 2):.0%} | {np.mean([r['label_mass'] for r in rows]):.2f} |")
            if part == "B":
                line += (f" {np.mean([r['forced'] for r in rows]):.2f} | "
                         f"{np.median([r['think_tokens'] for r in rows]):.0f} |")
            lines.append(line)
        means = [float(np.mean(interval_mean[i])) for i in sorted(interval_mean)]
        n_correct = sum(modal(np.array(interval_modal[i])) == i for i in interval_modal)
        monotone = all(a <= b for a, b in zip(means, means[1:]))
        lines += ["", f"Gate: interval means of E[rank] {[round(m, 2) for m in means]} "
                  f"({'monotone' if monotone else 'NOT monotone'}); correct option modal in {n_correct} of "
                  f"{len(interval_modal)} intervals. "
                  + ("Gate passed." if monotone and n_correct >= 6 and len(interval_modal) == 8 else
                     "Gate not passed: the edit results below are uninterpretable as horizon steering."
                     if part == "A" else "(Part B maps only the 8 interval horizons.)"), ""]
        if part == "A" and (args.out / "fit_explained.jsonl").exists():
            ex = summary_rows(args.out / "fit_explained.jsonl")
            lines += ["Variance of the 16 horizon means explained by the top k PCs (mean over edited positions): "
                      + ", ".join(f"k={e['k']}: {e['mean_explained']:.2f}" for e in ex), ""]

        # patch arms
        patch_arms = sorted(p for p in args.out.glob(f"{part}_*.jsonl")
                            if any(k in p.stem for k in ("patch", "subnull", "complement")))
        if patch_arms:
            full_slope = None
            lines += ["### Patch arms: recipient horizon r, donor horizon d", "",
                      "Slope: E[rank] per decade of donor horizon, within each (item, recipient), mean [95% CI over "
                      "scenarios]. Transfer: share of cases whose argmax equals the donor's own unedited argmax.", "",
                      "| arm | n | slope [CI] | % of full | transfer | label mass | mean edit norm |",
                      "|---|---|---|---|---|---|---|"]
            for p in patch_arms:
                rows = summary_rows(p)
                slope, ci = group_slopes(rows, lambda r: t_of_h[r["d"]], by_uid)
                arm = p.stem[len(part) + 1:]
                if arm == "patch_full":
                    full_slope = slope
                transfer = np.mean([argmax_rank(r, by_uid) == map_argmax[(r["base"], r["d"])] for r in rows])
                frac = f"{slope / full_slope:.0%}" if full_slope else ""
                lines.append(f"| {arm} | {len(rows)} | {slope:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {frac} | "
                             f"{transfer:.0%} | {np.mean([r['label_mass'] for r in rows]):.2f} | "
                             f"{np.mean([r['edit_norm'] for r in rows]) if 'edit_norm' in rows[0] else float('nan'):.1f} |")
                fig_series[(part, "patch", arm)] = rows
            lines.append("")
            for arm in ("patch_full", "patch_k4"):
                p = args.out / f"{part}_{arm}.jsonl"
                if not p.exists():
                    continue
                rows = summary_rows(p)
                recips = sorted({r["r"] for r in rows})
                donors = sorted({r["d"] for r in rows})
                lines += [f"E[rank], {arm} (rows: recipient; columns: donor; last column: recipient unedited)", "",
                          "| r \\ d | " + " | ".join(HORIZONS[d][1] for d in donors) + " | unedited |",
                          "|---" * (len(donors) + 2) + "|"]
                for rh in recips:
                    cells = []
                    for d in donors:
                        e = [exp_rank(r, by_uid) for r in rows if r["r"] == rh and r["d"] == d]
                        cells.append(f"{np.mean(e):.2f}" if e else "")
                    unedited = np.mean([v for (b, h), v in map_exp.items() if h == rh
                                        and b in {r["base"] for r in rows}])
                    lines.append(f"| {HORIZONS[rh][1]} | " + " | ".join(cells) + f" | {unedited:.2f} |")
                donor_own = [np.mean([v for (b, h), v in map_exp.items() if h == d
                                      and b in {r["base"] for r in rows}]) for d in donors]
                lines += ["| donor unedited | " + " | ".join(f"{v:.2f}" for v in donor_own) + " | |", ""]

        # steer arms
        steer_arms = sorted(p for p in args.out.glob(f"{part}_*.jsonl")
                            if any(k in p.stem for k in ("curve", "linear", "steer")))
        if steer_arms:
            lines += ["### Steer arms: recipient horizon r, target t* (log10 years)", "",
                      "Modal path: the modal argmax rank over items at each t*, per recipient.", "",
                      "| arm | n | slope [CI] per decade | options modal somewhere | monotone (per recipient) | "
                      "min label mass over t* |", "|---|---|---|---|---|---|"]
            for p in steer_arms:
                rows = summary_rows(p)
                arm = p.stem[len(part) + 1:]
                slope, ci = group_slopes(rows, lambda r: r["t_star"], by_uid)
                visited, mono = set(), []
                for rh in sorted({r["r"] for r in rows}):
                    path_modes = []
                    for t in sorted({r["t_star"] for r in rows if r["r"] == rh}):
                        sel = [r for r in rows if r["r"] == rh and r["t_star"] == t]
                        path_modes.append(modal(np.array([argmax_rank(r, by_uid) for r in sel])))
                    visited |= set(path_modes)
                    mono.append(all(a <= b for a, b in zip(path_modes, path_modes[1:])))
                mass = {}
                for r in rows:
                    mass.setdefault(r["t_star"], []).append(r["label_mass"])
                lines.append(f"| {arm} | {len(rows)} | {slope:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {len(visited)} "
                             f"{sorted(visited)} | {mono} | {min(np.mean(v) for v in mass.values()):.2f} |")
                fig_series[(part, "steer", arm)] = rows
            lines.append("")
            for rh in sorted({r["r"] for p in steer_arms for r in summary_rows(p)}):
                arms = [(p.stem[len(part) + 1:], [r for r in summary_rows(p) if r["r"] == rh]) for p in steer_arms]
                ts = sorted({r["t_star"] for _, rows in arms for r in rows})
                lines += [f"E[rank] (modal) from recipient {HORIZONS[rh][1]}:", "",
                          "| t* | years | " + " | ".join(a for a, _ in arms) + " |", "|---" * (len(arms) + 2) + "|"]
                for t in ts:
                    cells = []
                    for _, rows in arms:
                        sel = [r for r in rows if r["t_star"] == t]
                        cells.append(f"{np.mean([exp_rank(r, by_uid) for r in sel]):.2f} "
                                     f"({modal(np.array([argmax_rank(r, by_uid) for r in sel]))})" if sel else "")
                    lines.append(f"| {t:+.2f} | {10 ** t:.2g} | " + " | ".join(cells) + " |")
                lines.append("")
    text = "\n".join(lines)
    (args.out / "report.md").write_text(text)
    print(text)
    draw_figure(args.out, fig_series, by_uid)


def draw_figure(out, series, by_uid):
    """Part A: mean E[rank] against donor t (patch arms) and against t* (steer arms, one panel per recipient)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    steer = {arm: rows for (part, kind, arm), rows in series.items() if part == "A" and kind == "steer"}
    patch = {arm: rows for (part, kind, arm), rows in series.items() if part == "A" and kind == "patch"}
    if not steer and not patch:
        return
    fig, axes = plt.subplots(1, 1 + len(STEER_RECIPIENTS), figsize=(4.2 * (1 + len(STEER_RECIPIENTS)), 3.6),
                             sharey=True)
    for arm, rows in patch.items():
        null = arm.startswith("subnull")
        xs = sorted({r["d"] for r in rows})
        ys = [np.mean([exp_rank(r, by_uid) for r in rows if r["d"] == d]) for d in xs]
        axes[0].plot([T[d] for d in xs], ys, color="0.7" if null else None, lw=1 if null else 2,
                     label=None if null else arm, marker=None if null else "o", ms=3)
    axes[0].set(title="patch: mean over recipients", xlabel="donor horizon, log10 years", ylabel="E[rank]")
    axes[0].legend(fontsize=7)
    for ax, rh in zip(axes[1:], STEER_RECIPIENTS):
        for arm, rows in steer.items():
            sel = [r for r in rows if r["r"] == rh]
            if not sel:
                continue
            null = arm.startswith("steernull")
            ts = sorted({r["t_star"] for r in sel})
            ys = [np.mean([exp_rank(r, by_uid) for r in sel if r["t_star"] == t]) for t in ts]
            ax.plot(ts, ys, color="0.7" if null else None, lw=1 if null else 2, label=None if null else arm)
        ax.axvline(T[rh], color="k", lw=0.5, ls=":")
        ax.set(title=f"steer from {HORIZONS[rh][1]}", xlabel="t*, log10 years")
        ax.legend(fontsize=7)
    for ax in axes:
        for b in [math.log10(d) for d, _ in s8.DELAYS[1:]]:
            ax.axvline(b, color="0.9", lw=0.5, zorder=0)
        ax.set_ylim(0, 7)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["items", "partA", "partB", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=None, help="states and fit (large); default <out>/../cache_steer8_patch")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=16, help="forward-pass batch")
    p.add_argument("--gen-batch", type=int, default=64)
    p.add_argument("--think-cap", type=int, default=THINK_CAP)
    p.add_argument("--max-cases", type=int, default=0, help="smoke runs only: cut every arm to its first N cases")
    p.add_argument("--deadline", type=float, default=0, help="unix time; no arm starts that can't finish before it")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache = args.cache or args.out.parent / "cache_steer8_patch"
    if args.stage == "items":
        items = build_items()
        check_items(items)
        s8.write_arm(args.out / "items.jsonl", items)
        print(f"{len(items)} items -> {args.out / 'items.jsonl'}\n\n{items[17]['prompt']}")
        return
    if args.stage == "report":
        stage_report(args)
        return
    tok, model, hook = load_model(args.model, "bfloat16" if args.device != "cpu" else "float32", args.device)
    {"partA": stage_part_a, "partB": stage_part_b}[args.stage](args, tok, model, hook)


if __name__ == "__main__":
    main()
