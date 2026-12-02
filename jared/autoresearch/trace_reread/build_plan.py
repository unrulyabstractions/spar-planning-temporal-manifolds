"""Build the teacher-forcing plan of trace_reread (SPEC.md) on CPU with the Qwen3-8B tokenizer: per set and condition,
the reasoning token ids to score (each cached trace up to its label, edited where the condition says) and the prompt
state to score them under. score.py runs it on the box; nothing here needs the model.

Every edited row is checked: its ids decode to the string edit of the original reasoning, and the ids outside the
edited tokens are the original ones (trace_edit.splice). Writes inputs/plan_<set>.json.gz and prints, per condition,
the rows, the edits per row and the token-length change.

Usage (mp env, from this directory): python build_plan.py [SET ...]   (default: every set)
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "steering"), str(ROOT / "prompt_bank")]
import replay_eval as rv  # noqa: E402
import trace_edit as te  # noqa: E402

RESULTS = Path("/home/Jared/SPAR/results")
INPUTS = HERE / "inputs"
T0 = {"bank": "prompt_bank/data/t0_s0/prompts.jsonl", "run": "jared/autoresearch/trace_reread/inputs/run_t0",
      "items": "jared/autoresearch/trace_reread/inputs/items_t0.jsonl", "noop": RESULTS / "t2/think2/M/gencheck"}
CITY = {"bank": "jared/autoresearch/trace_reread/inputs/bank_city_values/prompts.jsonl",
        "run": "jared/autoresearch/trace_reread/inputs/run_city_values",
        "items": "jared/autoresearch/trace_reread/inputs/items_city_values.jsonl",
        "noop": RESULTS / "t3/think3/et/city_values/gencheck"}
NOOP_CONDS = ["base", "A", "A_first", "A_last", "SHAM", "B", "B_text"] + [f"B_null[{i}]" for i in range(6)]
PATCHED_CONDS = ["C", "D", "E", "C_rev", "D_rev"]
# set -> (inputs, patch kind, layer, dir of the patched traces, patched arm, conditions)
SETS = {
    "P": (T0, "full", 16, RESULTS / "t2/think2/M/gencheck", "patch:full@horizon", NOOP_CONDS + PATCHED_CONDS),
    "S1": (T0, "dpc4", 16, RESULTS / "t3/think3/R/gencheck", "patch:dpc4@horizon", ["B", "C", "D", "C_rev", "D_rev"]),
    "S2": (T0, "full", 24, RESULTS / "t3/think3/L24/gencheck", "patch:full@horizon", ["B", "C", "D", "C_rev", "D_rev"]),
    "S3": (T0, "full", 8, RESULTS / "t3/think3/L8/gencheck", "patch:full@horizon", ["B", "C", "D", "C_rev", "D_rev"]),
    "S4": (CITY, "full", 16, RESULTS / "t3/think3/et/city_values/gencheck", "patch:full@horizon",
           ["base", "A", "A_first", "A_last", "B", "C", "D", "C_rev", "D_rev"]),
}
# what each condition scores: (prompt state, which trace, edit). The prompt state is noop, patch (the set's patch),
# text (the prompt rewritten to the source horizon) or null:<i>; the trace is the noop's or the patched run's.
CONDITIONS = {
    "base": ("noop", "noop", None), "A": ("noop", "noop", ("unit", "all", "own")),
    "A_first": ("noop", "noop", ("unit", "first", "own")), "A_last": ("noop", "noop", ("unit", "last", "own")),
    "SHAM": ("noop", "noop", ("digit", "all", "own")), "B": ("patch", "noop", None), "B_text": ("text", "noop", None),
    **{f"B_null[{i}]": (f"null:{i}", "noop", None) for i in range(6)},
    "C": ("patch", "patched", None), "D": ("noop", "patched", None), "E": ("patch", "noop", ("unit", "all", "own")),
    "C_rev": ("patch", "patched", ("unit", "all", "source")), "D_rev": ("noop", "patched", ("unit", "all", "source")),
}


def read_jsonl(p):
    return [json.loads(line) for line in open(p)]


def reasoning(tok, end_think, trace):
    """The trace's ids up to its label (the readout reads the next position), or None if it has no label."""
    idx, _ = rv.locate_label(tok, trace["ids"], end_think, True)
    return None if idx is None else trace["ids"][:idx]


def edited(tok, ids, horizon, sign, edit):
    """(new ids, number of edits, length change) of a reasoning under an edit (mode, which, own|source)."""
    if edit is None:
        return ids, 0, 0
    mode, which, whose = edit
    text = tok.decode(ids, skip_special_tokens=False)
    if whose == "own":
        edits = te.horizon_edits(text, horizon, mode, sign, which)
    else:      # the patched trace's source rung, put back to the prompt's: one rung against the sign
        src_rung = te.SINGULAR[te.stepped_unit(horizon.split(" ", 1)[1], sign).lower()]
        edits = te.horizon_edits(text, horizon, mode, -sign, which, rung=src_rung)
    new = te.splice(tok, ids, edits)
    want = text
    for a, b, s in sorted(edits, reverse=True):
        want = want[:a] + s + want[b:]
    if tok.decode(new, skip_special_tokens=False) != want:
        raise AssertionError(f"splice does not reproduce the string edit ({len(edits)} edits)")
    return new, len(edits), len(new) - len(ids)


def build(name):
    inp, patch, layer, pdir, arm, conds = SETS[name]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    end_think = tok.convert_tokens_to_ids("</think>")
    bank = {r["uid"]: r for r in read_jsonl(ROOT / inp["bank"])}
    items = [it for it in read_jsonl(ROOT / inp["items"]) if it["split"] == "verification"]
    noop_tr = {t["uid"]: t for t in read_jsonl(inp["noop"] / "traces" / "none.s0.jsonl")}
    patched_tr = {s: {t["uid"]: t for t in read_jsonl(pdir / "traces" / f"{arm}{'+' if s > 0 else '-'}.s0.jsonl")}
                  for s in (1, -1)}
    stored = {"noop": {r["uid"]: r for r in read_jsonl(inp["noop"] / "none.jsonl")},
              **{s: {r["uid"]: r for r in read_jsonl(pdir / f"{arm}{'+' if s > 0 else '-'}.jsonl")} for s in (1, -1)}}
    uids = [it["uid"] for it in items if it["uid"] in noop_tr]
    for u in uids:                                    # the traces were generated from this bank's prompt text
        for t in (noop_tr[u], patched_tr[1][u], patched_tr[-1][u]):
            if t["prompt"] != bank[u]["text"]:
                raise AssertionError(f"{u}: trace prompt differs from the bank text")
    base_ids = {u: reasoning(tok, end_think, noop_tr[u]) for u in uids}
    pat_ids = {s: {u: reasoning(tok, end_think, patched_tr[s][u]) for u in uids} for s in (1, -1)}
    plan = {"set": name, "patch": patch, "layer": layer, "bank": inp["bank"], "run": inp["run"], "items": inp["items"],
            "uids": uids, "stored_y": {"noop": {u: stored["noop"][u]["y"] for u in uids},
                                       "+": {u: stored[1][u]["y"] for u in uids},
                                       "-": {u: stored[-1][u]["y"] for u in uids}},
            "forced": {"noop": {u: noop_tr[u]["forced"] for u in uids}, "+": {u: patched_tr[1][u]["forced"] for u in uids},
                       "-": {u: patched_tr[-1][u]["forced"] for u in uids}},
            "conditions": []}
    for c in conds:
        prompt, which_trace, edit = CONDITIONS[c]
        rows, n_edits, d_len = [], [], []
        for sign in ((0,) if c == "base" else (1, -1)):
            for u in uids:
                src = base_ids[u] if which_trace == "noop" else pat_ids[sign][u]
                if src is None:
                    continue
                ids, n, d = edited(tok, src, bank[u]["horizon"], sign, edit)
                rows.append({"uid": u, "sign": sign, "ids": ids, "n_edits": n, "d_len": d})
                n_edits.append(n), d_len.append(d)
        plan["conditions"].append({"name": c, "prompt": prompt, "trace": which_trace, "edit": edit, "rows": rows})
        print(f"{name} {c:10s} prompt {prompt:7s} trace {which_trace:7s} rows {len(rows):3d}  edits/row "
              f"{np.mean(n_edits):5.1f} (rows with none {np.mean(np.array(n_edits) == 0):.2f})  "
              f"length change {np.mean(d_len):+.2f} [{min(d_len)}, {max(d_len)}]")
    INPUTS.mkdir(exist_ok=True)
    with gzip.open(INPUTS / f"plan_{name}.json.gz", "wt") as f:
        json.dump(plan, f)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(SETS):
        build(name)
