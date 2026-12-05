"""autoresearch/scratch/steer8_nohorizon.py (E24) on the real Qwen3-8B tokenizer and a tiny random Qwen3: items, the
prompt-only push under left padding, the label readout in both option orders, and the stages end to end on CPU."""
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
import steer8_nohorizon as s8  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    t = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    t.padding_side = "left"
    return t


@pytest.fixture(scope="module")
def tiny(tok):
    torch.manual_seed(0)
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=19, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=len(tok), head_dim=8)
    model = Qwen3ForCausalLM(config).eval()
    push = s8.Push()
    s8.decoder_layers(model)[s8.LAYER - 1].register_forward_hook(push)
    return model, push


def test_items_are_monotone_with_no_horizon_and_both_orders():
    items = s8.build_items()
    s8.check_items(items)
    fwd = next(it for it in items if it["order"] == "fwd")
    rev = next(it for it in items if it["scenario"] == fwd["scenario"] and it["order"] == "rev")
    assert "a) " + f"{fwd['payouts'][0]:,} dollars in 3 months." in fwd["prompt"]
    assert "a) " + f"{rev['payouts'][7]:,} dollars in 30 years." in rev["prompt"]


def test_rank_probs_map_labels_to_delay_ranks():
    items = {it["uid"]: it for it in s8.build_items()}
    logits = [5.0] + [0.0] * 7                          # the model puts its mass on label a)
    fwd, rev = (next(it for it in items.values() if it["order"] == o) for o in ("fwd", "rev"))
    assert s8.rank_probs({"label_logits": logits}, fwd).argmax() == 0     # a) = 3 months
    assert s8.rank_probs({"label_logits": logits}, rev).argmax() == 7     # a) = 30 years


def test_label_ids_are_single_tokens(tok):
    assert len(set(s8.label_ids(tok))) == 8


def test_push_touches_only_prompt_tokens_and_is_padding_invariant(tok, tiny):
    model, push = tiny
    items = s8.build_items()[:3]
    prompts = [s8.chat_prompt_ids(tok, it["prompt"]) for it in items]
    prompts[1] = prompts[1][:-20]                       # unequal lengths, so the batch is padded
    suffix = tok.encode("<think>\n\n</think>\n\nI choose:", add_special_tokens=False)
    seqs = [p + suffix for p in prompts]
    pushed = [len(p) for p in prompts]
    delta = torch.randn(32) * 5
    batched = s8.read_slot(model, tok, push, seqs, pushed, delta, 3, "cpu")
    single = [s8.read_slot(model, tok, push, [s], [n], delta, 1, "cpu")[0] for s, n in zip(seqs, pushed)]
    for b, s in zip(batched, single):
        assert np.allclose(b["label_logits"], s["label_logits"], atol=1e-3)
    plain = s8.read_slot(model, tok, push, seqs, pushed, None, 3, "cpu")
    assert not np.allclose(plain[0]["label_logits"], batched[0]["label_logits"], atol=1e-3)
    # zero pushed tokens == no push
    none_pushed = s8.read_slot(model, tok, push, seqs, [0, 0, 0], delta, 3, "cpu")
    for a, b in zip(none_pushed, plain):
        assert np.allclose(a["label_logits"], b["label_logits"], atol=1e-4)
    # pushing the suffix too changes the answer: the mask stops at the prompt
    all_pushed = s8.read_slot(model, tok, push, seqs, [len(s) for s in seqs], delta, 3, "cpu")
    assert not np.allclose(all_pushed[0]["label_logits"], batched[0]["label_logits"], atol=1e-3)


def test_generate_pushes_the_prefill_like_a_full_forward(tok, tiny):
    """A greedy step under generate() equals the argmax of one full forward with the push on the prompt only."""
    model, push = tiny
    prompts = [s8.chat_prompt_ids(tok, it["prompt"]) for it in s8.build_items()[:2]]
    prompts[0] = prompts[0][:-15]
    delta = torch.randn(32) * 5
    ids, attn, mask = s8.left_pad(prompts, [len(p) for p in prompts], tok.pad_token_id)
    push.delta, push.mask = delta, mask
    gen = model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=3, do_sample=False,
                         pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
    push.delta = None
    new = gen[:, ids.shape[1]:].tolist()
    for i, p in enumerate(prompts):
        seq = p + new[i][:2]      # the third token is predicted from prompt + first two generated tokens
        lab = s8.read_slot(model, tok, push, [seq], [len(p)], delta, 1, "cpu")[0]
        assert lab["top_token"] == tok.decode([new[i][2]])


def test_stages_end_to_end_on_cpu(tok, tiny, tmp_path):
    model, _ = tiny
    model_dir = tmp_path / "tiny"
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    trend = tmp_path / "trend.npz"
    np.savez(trend, direction=np.random.default_rng(0).standard_normal(32))
    out = tmp_path / "out"
    base = [sys.executable, str(SCRATCH / "steer8_nohorizon.py")]
    common = ["--out", str(out), "--model", str(model_dir), "--trend", str(trend), "--device", "cpu", "--batch", "16",
              "--gen-batch", "48", "--think-cap", "4"]
    for stage in ("items", "partA", "partB", "fp32", "partB", "report"):
        subprocess.run(base + [stage] + common, check=True, capture_output=True, timeout=1800)
    assert len(list(out.glob("A_*.jsonl"))) == len(s8.STRENGTHS_A) * (1 + s8.N_NULLS) - s8.N_NULLS
    assert len(list(out.glob("B_*.jsonl"))) == len(s8.ARMS_B)
    assert len(list(out.glob("Bfp32_*.jsonl"))) == len(s8.ARMS_B)
    rows = [json.loads(line) for line in (out / "B_trend_+1.00.jsonl").read_text().splitlines()]
    assert len(rows) == 48 and all(r["forced"] for r in rows)     # 4 tokens never reach </think>
    report = (out / "report.md").read_text()
    assert "## Part A" in report and "## Part Bfp32" in report and "**null0**" in report
