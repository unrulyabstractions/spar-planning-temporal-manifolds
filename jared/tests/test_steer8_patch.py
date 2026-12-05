"""autoresearch/scratch/steer8_patch.py (E25) on the real Qwen3-8B tokenizer and a tiny random Qwen3 (fp32, CPU): items
and the edited span, the additive-block edit under left padding, the patch/curve/projection algebra, the prefill-only
edit under generate(), and the stages end to end."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

SCRATCH = Path(__file__).resolve().parents[1] / "autoresearch" / "scratch"
sys.path.insert(0, str(SCRATCH))
import steer8_patch as sp  # noqa: E402

HIDDEN = 32


@pytest.fixture(scope="module")
def tok():
    t = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    t.padding_side = "left"
    return t


@pytest.fixture(scope="module")
def tiny(tok):
    torch.manual_seed(0)
    config = Qwen3Config(hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=19, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=len(tok), head_dim=8)
    model = Qwen3ForCausalLM(config).eval()
    hook = sp.Layer16()
    sp.s8.decoder_layers(model)[sp.LAYER - 1].register_forward_hook(hook)
    return model, hook


@pytest.fixture(scope="module")
def items():
    return sp.build_items()


@pytest.fixture(scope="module")
def layout(tok, items):
    ids, n_prompt = sp.edit_layout(tok, items)
    suffix = tok.encode(sp.SUFFIX_A, add_special_tokens=False)
    return [p + suffix for p in ids], n_prompt + len(suffix), ids, n_prompt


def unedited(model, hook, tok, seqs, n_edit):
    reads, states = sp.read_batch(model, tok, hook, seqs, [0] * len(seqs), [None] * len(seqs), "cpu", capture=n_edit)
    return reads, states


def test_items_state_one_horizon_with_the_right_answer(items):
    sp.check_items(items)
    it = next(i for i in items if i["h"] == 7 and i["order"] == "fwd")
    assert "time horizon: 4 years." in it["prompt"] and it["correct_rank"] == 3        # 2 years is the latest within 4
    assert {i["split"] for i in items if i["scenario"].endswith("_p8000")} == {"test"}
    assert {i["split"] for i in items if i["scenario"].endswith("_p5000")} == {"fit"}


def test_edited_span_is_the_unit_token_onward_and_the_same_for_every_item(tok, items, layout):
    _, n_edit, ids, n_prompt = layout
    assert n_prompt == 52 and n_edit == 59
    for p, it in zip(ids[:16], items[:16]):
        assert tok.decode(p[-n_prompt:]).startswith(" " + it["horizon"].split()[1])


def test_block_edit_is_padding_invariant_and_none_is_no_edit(tok, tiny, layout):
    model, hook = tiny
    seqs, n_edit, _, _ = layout
    batch = [seqs[0], seqs[3], seqs[11]]                 # 4 months (244 tokens), 10 months and 15 years (245)
    assert len({len(s) for s in batch}) == 2
    gen = torch.Generator().manual_seed(1)
    blocks = [torch.randn(n_edit, HIDDEN, generator=gen) * 3 for _ in batch]
    starts = [len(s) - n_edit for s in batch]
    together, _ = sp.read_batch(model, tok, hook, batch, starts, blocks, "cpu")
    alone = [sp.read_batch(model, tok, hook, [s], [st], [b], "cpu")[0][0]
             for s, st, b in zip(batch, starts, blocks)]
    for a, b in zip(together, alone):
        assert np.allclose(a["label_logits"], b["label_logits"], atol=1e-3)
    plain, _ = unedited(model, hook, tok, batch, n_edit)
    zero, _ = sp.read_batch(model, tok, hook, batch, starts, [torch.zeros(n_edit, HIDDEN)] * 3, "cpu")
    for a, b in zip(plain, zero):
        assert np.allclose(a["label_logits"], b["label_logits"], atol=1e-4)
    assert not np.allclose(plain[0]["label_logits"], together[0]["label_logits"], atol=1e-3)


def test_full_patch_reproduces_the_donor_when_the_prefix_is_shared(tok, tiny, items, layout):
    """'4 months' and '4 years' differ only from the unit token on, so the full patch is an exact donor swap there."""
    model, hook = tiny
    seqs, n_edit, _, _ = layout
    rec = next(i for i, it in enumerate(items) if it["h"] == 0)
    don = next(i for i, it in enumerate(items) if it["h"] == 7 and it["base"] == items[rec]["base"])
    assert seqs[rec][:-n_edit] == seqs[don][:-n_edit]
    reads, states = unedited(model, hook, tok, [seqs[rec], seqs[don]], n_edit)
    block = sp.edit_block("patch_full", {"r": 0, "rec": 0, "don": 1}, states, None)
    patched, _ = sp.read_batch(model, tok, hook, [seqs[rec]], [len(seqs[rec]) - n_edit], [block], "cpu")
    assert np.allclose(patched[0]["label_logits"], reads[1]["label_logits"], atol=1e-3)
    assert not np.allclose(reads[0]["label_logits"], reads[1]["label_logits"], atol=1e-3)


def fake_fit(n_pos=5, d=HIDDEN, seed=0):
    gen = torch.Generator().manual_seed(seed)
    states = torch.randn(768, n_pos, d, generator=gen)
    items = sp.build_items()
    for i, it in enumerate(items):          # a horizon signal along a curve, so the fit has something to find
        states[i, :, 0] += 30 * it["t"]
        states[i, :, 1] += 20 * it["t"] ** 2
    return states, items, sp.fit_curve(states, items)


def test_fit_bases_are_orthonormal_and_find_the_horizon_plane():
    _, _, fit = fake_fit()
    eye = torch.eye(sp.K_MAX)
    for j in range(fit["Q"].shape[0]):
        assert torch.allclose(fit["Q"][j] @ fit["Q"][j].T, eye, atol=1e-4)
        for k in range(sp.SUB_NULLS):
            assert torch.allclose(fit["sub_nulls"][k, j] @ fit["sub_nulls"][k, j].T, torch.eye(4), atol=1e-4)
    plane = fit["Q"][0, :2]                                     # the top-2 PCs should span dims 0 and 1
    assert float(plane[:, :2].norm() ** 2) > 1.8
    assert torch.allclose(fit["steer_dirs"].norm(dim=-1), torch.ones(sp.STEER_NULLS, fit["Q"].shape[0]), atol=1e-5)


def test_edit_algebra():
    states, items, fit = fake_fit()
    rec, don = 0, 7
    case = {"r": 0, "rec": rec, "don": don, "t_star": sp.T[0]}
    full = sp.edit_block("patch_full", case, states, fit)
    assert torch.allclose(full, states[don] - states[rec])
    assert torch.equal(sp.edit_block("patch_full", {**case, "don": rec}, states, fit), torch.zeros_like(full))
    k4 = sp.edit_block("patch_k4", case, states, fit)
    assert torch.allclose(k4 + sp.edit_block("complement_k4", case, states, fit), full, atol=1e-5)
    identity = torch.eye(HIDDEN).expand(full.shape[0], HIDDEN, HIDDEN)
    assert torch.allclose(sp.project(identity, full), full, atol=1e-5)          # k = d subspace patch == full patch
    for kind in ("curve_full", "curve_k4", "linear", "steernull0"):
        assert float(sp.edit_block(kind, case, states, fit).abs().max()) < 1e-5     # t* = t_r: no edit
    mid = {**case, "t_star": (sp.T[3] + sp.T[4]) / 2}
    expect = (fit["mu"][3] + fit["mu"][4]) / 2 - fit["mu"][0]
    assert torch.allclose(sp.edit_block("curve_full", mid, states, fit), expect, atol=1e-5)
    assert torch.allclose(sp.curve_at(fit["mu"], sp.T[9]), fit["mu"][9], atol=1e-5)
    curve = sp.edit_block("curve_full", mid, states, fit)
    null = sp.edit_block("steernull1", mid, states, fit)
    assert torch.allclose(null.norm(dim=-1), curve.norm(dim=-1), atol=1e-4)
    lin = sp.edit_block("linear", mid, states, fit)
    matched = sp.edit_block("steernull0:linear", mid, states, fit)
    assert torch.allclose(matched.norm(dim=-1), lin.norm(dim=-1), atol=1e-4)


def test_generate_edits_the_prefill_like_a_full_forward(tok, tiny, layout):
    """A greedy step under generate() equals the argmax of one full forward with the block on the prompt only."""
    model, hook = tiny
    _, _, ids, n_prompt = layout
    prompts = [ids[0], ids[4]]
    gen = torch.Generator().manual_seed(2)
    blocks = [torch.randn(n_prompt, HIDDEN, generator=gen) * 3 for _ in prompts]
    starts = [len(p) - n_prompt for p in prompts]
    pad, attn, _ = sp.s8.left_pad(prompts, [0, 0], tok.pad_token_id)
    hook.delta = sp.build_delta(pad.shape[1], [len(p) for p in prompts], starts, blocks, HIDDEN, "cpu")
    out = model.generate(input_ids=pad, attention_mask=attn, max_new_tokens=3, do_sample=False,
                         pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
    hook.delta = None
    new = out[:, pad.shape[1]:].tolist()
    for i, p in enumerate(prompts):
        read, _ = sp.read_batch(model, tok, hook, [p + new[i][:2]], [starts[i]], [blocks[i]], "cpu")
        assert read[0]["top_token"] == tok.decode([new[i][2]])


def test_stages_end_to_end_on_cpu(tok, tiny, tmp_path):
    model, _ = tiny
    model_dir = tmp_path / "tiny"
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    out = tmp_path / "out"
    base = [sys.executable, str(SCRATCH / "steer8_patch.py")]
    common = ["--out", str(out), "--model", str(model_dir), "--device", "cpu", "--batch", "32", "--gen-batch", "16",
              "--think-cap", "4", "--max-cases", "40"]
    for stage in ("items", "partA", "partB", "partA", "report"):
        subprocess.run(base + [stage] + common, check=True, capture_output=True, timeout=1800)
    names = {p.stem for p in out.glob("*.jsonl")}
    expect_a = {"A_map", "A_patch_full", "A_patch_k2", "A_patch_k4", "A_patch_k8", "A_complement_k4", "A_curve_k4",
                "A_curve_full", "A_linear"} | {f"A_subnull{k}" for k in range(sp.SUB_NULLS)} | {
        f"A_steernull{k}" for k in range(sp.STEER_NULLS)}
    assert expect_a <= names
    assert {"B_map", "B_patch_full", "B_patch_k4"} <= names
    assert len([n for n in names if n.startswith("B_steer_")]) == 1
    assert len([n for n in names if n.startswith("B_steernull0_")]) == 1
    rows = [json.loads(line) for line in (out / "B_patch_full.jsonl").read_text().splitlines()]
    assert len(rows) == 40 and all(r["forced"] for r in rows) and all(r["d"] != r["r"] for r in rows)
    assert len((out / "A_map.jsonl").read_text().splitlines()) == 768
    report = (out / "report.md").read_text()
    assert "## Part A" in report and "## Part B" in report and "Gate" in report and "patch_full" in report
    assert (out / "summary.png").exists()
