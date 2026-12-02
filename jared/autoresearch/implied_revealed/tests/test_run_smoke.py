"""run.py end to end on a tiny random Qwen3 (CPU, seconds): phases A, V, G, S on a slice of the real banks, with the
real tokenizer. Checks the plumbing (shapes, sites, resumable traces, forced closing), not any number."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import run  # noqa: E402


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(run.MODEL)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=26,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=8192)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).eval()

    def fake_load(dtype):
        return tok, model
    monkeypatch.setattr(run, "load", fake_load)
    # CPU instead of CUDA
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(run.torch.cuda, "empty_cache", lambda: None)
    orig_full, orig_arange, orig_tensor = torch.full, torch.arange, torch.tensor

    def strip(kw):
        kw.pop("device", None)
        return kw
    monkeypatch.setattr(run.torch, "full", lambda *a, **k: orig_full(*a, **strip(k)))
    monkeypatch.setattr(run.torch, "arange", lambda *a, **k: orig_arange(*a, **strip(k)))
    monkeypatch.setattr(run.torch, "tensor", lambda *a, **k: orig_tensor(*a, **strip(k)))
    # a slice of each bank
    bank = [json.loads(line) for line in open(HERE / "bank.jsonl")]
    pick = [r for r in bank if r["kind"] == "fit"][:3] + [r for r in bank if r["cls"] == "age_new"][:6] + \
           [r for r in bank if r["cls"] == "none_T"][:3]
    data = tmp_path / "data"
    data.mkdir()
    for name, rows in (("bank", pick), ("verbal", [json.loads(line) for line in open(HERE / "verbal.jsonl")][:3]),
                       ("think", [json.loads(line) for line in open(HERE / "think.jsonl")][:3])):
        with open(data / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    monkeypatch.setattr(run, "HERE", data)
    monkeypatch.setattr(run, "GEN_CAP", 6)
    monkeypatch.setattr(run, "BATCH", 4)
    monkeypatch.setattr(run, "GEN_BATCH", 2)
    yield tmp_path, pick


def test_phases(tiny):
    tmp, pick = tiny
    out = tmp / "out"
    out.mkdir()
    tok, model = run.phase_a(out)
    rows = [json.loads(line) for line in open(out / "A_rows.jsonl")]
    assert [r["uid"] for r in rows] == [r["uid"] for r in pick]
    assert all(np.isfinite(r["y"]) and 0 <= r["mass"] <= 1 for r in rows)
    st = np.load(out / "A_states.npz")
    keep = [r for r in pick if r["kind"] == "fit" or r["ratio"] == 50]
    assert list(st["uids"]) == [r["uid"] for r in keep]
    for k, r in enumerate(keep):
        for site in ("cue_mean", "cue_last", "age_tok"):
            has = (r["pos"]["cue_first"] if site == "cue_mean" else r["pos"][site]) is not None
            assert np.isfinite(st[f"L16_{site}"][k]).all() == has
        assert np.isfinite(st["L8_prompt_end"][k]).all()
    run.phase_v(out, tok, model)
    assert len(open(out / "verbal.jsonl").readlines()) == 3
    run.phase_g(out, deadline=1e12)
    run.phase_g(out, deadline=1e12)                      # resumes: nothing left
    traces = [json.loads(line) for line in open(out / "G_traces.jsonl")]
    assert len(traces) == 3 and all(t["n"] <= 6 for t in traces)
    run.phase_s(out)
    s = [json.loads(line) for line in open(out / "S_rows.jsonl")]
    assert len(s) == 3 and all(np.isfinite(r["y"]) for r in s)
    assert all(r["forced"] == (not t["closed"]) for r, t in zip(sorted(s, key=lambda r: r["uid"]),
                                                               sorted(traces, key=lambda t: t["uid"])))
