"""Engine checks on a tiny random Qwen3 (CPU, float32)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import Engine, HeadPatch, ResidualEdit, Row, apply_residual_edit  # noqa: E402


@pytest.fixture(scope="module")
def eng():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=64, pad_token_id=0)
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).eval()
    return Engine(model)


A = [5, 9, 11, 20, 7, 33, 41, 12, 8, 3]
B = [5, 9, 11, 20, 50, 33, 41, 12, 8, 3]     # differs from A at position 4 only
P = 4


def row(ids, edits=()):
    return Row(ids=ids, read_pos=len(ids) - 1, near_id=10, far_id=13, edits=list(edits))


def test_y_matches_plain_forward(eng):
    res = eng.run([row(A), row(B[:8])])
    for b, ids in enumerate([A, B[:8]]):
        logits = eng.model(input_ids=torch.tensor([ids])).logits[0, -1]
        assert res["y"][b] == pytest.approx(float(logits[13] - logits[10]), abs=1e-4)
        p = torch.softmax(logits, -1)
        assert res["mass"][b] == pytest.approx(float(p[13] + p[10]), abs=1e-5)


def test_residual_patch_after_the_difference_gives_the_source(eng):
    src = eng.run([row(B)], capture_layers=(2,), capture_positions=[list(range(len(B)))])
    H = src["hidden"][2][0]
    edits = [ResidualEdit(layer=2, pos=p, target=H[p]) for p in range(P, len(A))]
    patched = eng.run([row(A, edits), row(A)])
    assert patched["y"][0] == pytest.approx(src["y"][0], abs=1e-4)
    assert abs(patched["y"][1] - src["y"][0]) > 1e-3        # the edit is what changed it


def test_in_then_out_of_a_basis_is_the_full_patch():
    rng = np.random.default_rng(0)
    h = torch.tensor(rng.standard_normal(16))
    target = rng.standard_normal(16)
    U = np.linalg.qr(rng.standard_normal((16, 3)))[0]
    step = apply_residual_edit(h, ResidualEdit(0, 0, target=target, basis=U, mode="in"))
    both = apply_residual_edit(step, ResidualEdit(0, 0, target=target, basis=U, mode="out"))
    np.testing.assert_allclose(both.numpy(), target, atol=1e-10)
    # "in" only changes coordinates along U
    np.testing.assert_allclose((step - h).numpy() @ (np.eye(16) - U @ U.T), 0, atol=1e-10)
    np.testing.assert_allclose(step.numpy() @ U, target @ U, atol=1e-10)


def test_head_patches_everywhere_after_the_difference_give_the_source(eng):
    src = eng.run([row(B)], capture_o_proj=True, capture_layers=(0,), capture_positions=[list(range(len(B)))])
    emb = src["hidden"][0][0]
    positions = list(range(P, len(A)))
    edits = [ResidualEdit(layer=0, pos=p, target=emb[p]) for p in positions]
    n_layers = len(eng.layers)
    for L in range(n_layers):
        edits.append(HeadPatch(layer=L, heads=list(range(eng.n_heads)), positions=positions,
                               source=src["o_proj"][0][L]))
    # attention outputs from B everywhere, and B's embedding at the changed token: MLPs then see B's residual too
    patched = eng.run([row(A, edits)])
    assert patched["y"][0] == pytest.approx(src["y"][0], abs=1e-4)
    # a single head changes y by a different amount than all heads
    one = eng.run([row(A, [HeadPatch(1, [2], positions, src["o_proj"][0][1])])])
    none = eng.run([row(A)])
    assert one["y"][0] != pytest.approx(none["y"][0], abs=1e-6)


def test_dla_sums_to_each_layer_attention_write(eng):
    res = eng.run([row(A)], dla=True, capture_o_proj=True)
    d = res["dla"][0]                                     # [layers, heads]
    model = eng.model
    norm = model.model.norm
    captured = {}
    hook = norm.register_forward_pre_hook(lambda m, a: captured.setdefault("x", a[0].detach()))
    model.model(input_ids=torch.tensor([A]))
    hook.remove()
    x = captured["x"][0, -1]
    rms = torch.sqrt(x.pow(2).mean() + norm.variance_epsilon)
    u = (model.lm_head.weight[13] - model.lm_head.weight[10]) * norm.weight
    for L, layer in enumerate(eng.layers):
        write = layer.self_attn.o_proj(res["o_proj"][0][L][-1])
        assert d[L].sum() == pytest.approx(float((write * u).sum() / rms), abs=1e-4)


def test_attention_rows_are_distributions(eng):
    res = eng.run([row(A), row(B)], attn_layers=(1,))
    a = res["attn"][1]                                    # [batch, heads, keys]
    assert a.shape == (2, eng.n_heads, len(A))
    np.testing.assert_allclose(a.sum(-1), 1, atol=1e-5)
