"""Horizon write spans and activation patching (patching.py, replay_eval's Replayer), on a tiny random Qwen3 with the
real Qwen3-8B tokenizer and chat template, so the horizon's tokens are found as on the box."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering"))

import analyze
import patching
import replay_eval as re_

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

# an option states the same duration as the horizon: only the CONSTRAINT line's may change
PROMPT = ("SITUATION: Plan for the future of the household.\n"
          "TASK: You, the head of the household, are tasked to choose the best investment:\n"
          "a) 200,000 dollars in {h}.\n"
          "b) 100,000 dollars in 6 months.\n"
          "OBJECTIVE: Think deeply about which option is preferable.\n"
          "CONSTRAINT: You must select the option that provides the greatest benefit for this time horizon: {h}.\n"
          "ACTION: Select one of the two options. Provide reasoning.\n"
          "FORMAT: I choose: <a) or b)>. My reasoning: <1-3 sentences>")


@pytest.mark.parametrize("horizon, decades, want", [
    ("7 years", 1, "70 years"), ("7 years", -1, "0.7 years"), ("10.32 years", 1, "103.2 years"),
    ("10.32 years", -1, "1.032 years"), ("100 weeks", 1, "1000 weeks"), ("110 seconds", -1, "11 seconds"),
    ("0.88 years", -1, "0.088 years")])
def test_scaled_horizon(horizon, decades, want):
    assert patching.scaled_horizon(horizon, decades) == want


@pytest.mark.parametrize("horizon, steps, want", [
    ("7 years", 1, "7 decades"), ("7 years", -1, "7 months"), ("1 week", -1, "1 day"), ("1 year", 1, "1 decade"),
    ("3 centuries", -1, "3 decades"), ("2 decades", 1, "2 centuries"), ("0.5 hours", 1, "0.5 days"),
    ("7 years", 0, "7 years")])
def test_unit_stepped_horizon(horizon, steps, want):
    assert patching.unit_stepped_horizon(horizon, steps) == want
    assert patching.source_horizon(horizon, steps, "unit") == want


@pytest.mark.parametrize("horizon, steps", [("5 seconds", -1), ("2 centuries", 1), ("3 fortnights", 1)])
def test_unit_stepped_horizon_refuses_off_the_ladder(horizon, steps):
    with pytest.raises(ValueError):
        patching.unit_stepped_horizon(horizon, steps)


@pytest.mark.parametrize("horizon, steps, want", [
    ("the short term", 1, "the long term"), ("the short term", -1, "the very short term"),
    ("until your newborn child starts high school", 1, "until your newborn child graduates from college"),
    ("until your newborn child starts high school", -2, "until your newborn child starts preschool"),
    ("the long term", 0, "the long term")])
def test_ladder_stepped_horizon(horizon, steps, want):
    assert patching.ladder_stepped_horizon(horizon, steps) == want
    assert patching.source_horizon(horizon, steps, "ladder") == want


@pytest.mark.parametrize("horizon, steps", [("the very long term", 1), ("until your newborn child starts crawling", -1),
                                            ("7 years", 1), ("the medium term", 1)])
def test_ladder_stepped_horizon_refuses_off_the_ladder(horizon, steps):
    with pytest.raises(ValueError):
        patching.ladder_stepped_horizon(horizon, steps)


def test_phrase_ladders_share_no_phrase():
    phrases = [p for ladder in patching.PHRASE_LADDERS for p in ladder]
    assert len(phrases) == len(set(phrases))


def test_source_horizon_scale_is_scaled_horizon():
    assert patching.source_horizon("7 years", -1) == patching.scaled_horizon("7 years", -1) == "0.7 years"


def test_with_horizon_changes_only_the_constraint_line():
    text = PROMPT.format(h="7 years")
    new = patching.with_horizon(text, "7 years", "70 years")
    assert "a) 200,000 dollars in 7 years." in new
    assert "time horizon: 70 years." in new and new.count("70 years") == 1


def test_span_indices():
    site = SimpleNamespace(token_indices=[10, 11, 12])
    assert patching.span_indices("horizon", site, 20) == [10, 11, 12]
    assert patching.span_indices("from_horizon", site, 20) == list(range(10, 20))
    assert patching.span_indices("horizon_last", site, 20) == [12]
    assert patching.span_indices("from_horizon_last", site, 20) == list(range(12, 20))


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3-8B tokenizer not in the local cache")


@pytest.fixture(scope="module")
def model(tok):
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def make_replayer(tok, model, horizons, write_span, reply_lens=(5, 9)):
    """A Replayer over prompts stating `horizons`, with made-up replies (token ids, no generation)."""
    from steer.hooks import steering

    def chat_text(text, thinking):
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=thinking)

    M = SimpleNamespace(model=model, tok=tok, lcm=SimpleNamespace(chat_text=chat_text))
    M.prompt_ids = lambda text, thinking: tok(chat_text(text, thinking), add_special_tokens=False)["input_ids"]
    rep = object.__new__(re_.Replayer)
    rep.M, rep.layer, rep.batch_size, rep.steering, rep.write_span = M, 1, 2, steering, write_span
    rep.thinking, rep._horizon, rep._options_end = True, {}, {}
    rep.bank = {f"u{i}": {"text": PROMPT.format(h=h), "horizon": h} for i, h in enumerate(horizons)}
    rep._cache = {u: (M.prompt_ids(b["text"], True), list(range(1000, 1000 + n)))
                  for (u, b), n in zip(rep.bank.items(), reply_lens)}
    items = [{"uid": u, "far_id": 3, "near_id": 4} for u in rep.bank]
    return rep, items


def block_outputs(model, run):
    """The residual stream after block 1 (what the hook at layer 1 writes), per forward pass inside run()."""
    from steer.layers import decoder_layers
    seen = []
    handle = decoder_layers(model)[1].register_forward_pre_hook(
        lambda m, args, kwargs: seen.append((args[0] if args else kwargs["hidden_states"]).clone()), with_kwargs=True)
    try:
        y, _ = run()
    finally:
        handle.remove()
    return seen, y


def rows_of_passes(rep, items):
    order = sorted(range(len(items)), key=lambda i: sum(map(len, rep.seqs(items[i]))))
    return [order[s: s + rep.batch_size] for s in range(0, len(order), rep.batch_size)]


@pytest.mark.parametrize("span", ["horizon", "horizon_last", "from_horizon"])
def test_horizon_spans_edit_only_their_tokens(tok, model, span):
    from steer.edits import LinearEdit
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], span)
    edit = LinearEdit(np.eye(32)[0], typical_norm=5.0)
    h0, _ = block_outputs(model, lambda: rep.run(items, edit, 0.0))
    h1, _ = block_outputs(model, lambda: rep.run(items, edit, 0.7))
    for rows, a, b in zip(rows_of_passes(rep, items), h0, h1):
        changed = (b - a).abs().amax(-1) > 0
        for r, i in enumerate(rows):
            site = rep.horizon_site(items[i])
            assert tok.decode([rep.seqs(items[i])[0][k] for k in site.token_indices]).strip() == \
                rep.bank[items[i]["uid"]]["horizon"]
            want = torch.zeros(changed.shape[1], dtype=torch.bool)
            want[patching.span_indices(span, site, len(rep.seqs(items[i])[0]))] = True
            assert torch.equal(changed[r], want), (span, i)


@pytest.mark.parametrize("span", ["horizon", "from_horizon"])
def test_full_patch_writes_the_source_states_at_aligned_tokens(tok, model, span):
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], span)
    edit = patching.PatchEdit()
    h0, _ = block_outputs(model, lambda: rep.run(items, edit, 0.0))
    h1, _ = block_outputs(model, lambda: rep.run(items, edit, 1.0))
    patch_span = patching.PATCH_SPANS[span]
    src = rep.source_states(items, 1, patch_span, 1)
    passes = rows_of_passes(rep, items)
    # the first run also captured the source prompts' passes (PatchEdit.prepare): keep the replay passes, which are last
    for rows, a, b in zip(passes, h0[-len(passes):], h1[-len(passes):]):
        for r, i in enumerate(rows):
            pos = patching.span_indices(patch_span, rep.horizon_site(items[i]), len(rep.seqs(items[i])[0]))
            assert torch.allclose(b[r, pos].float(), src[i], atol=1e-5)
            other = torch.ones(b.shape[1], dtype=torch.bool)
            other[pos] = False
            assert torch.equal(b[r, other], a[r, other])


def test_random_delta_patch_kicks_by_the_patch_size_in_a_random_direction(tok, model):
    rep, items = make_replayer(tok, model, ["7 years", "110 minutes"], "horizon")
    full = patching.PatchEdit(source="unit")
    h0, _ = block_outputs(model, lambda: rep.run(items, full, 0.0))
    h_full, _ = block_outputs(model, lambda: rep.run(items, full, 1.0))
    null = patching.RandomDeltaEdit(3, source="unit").share_sources(full)
    h_null, _ = block_outputs(model, lambda: rep.run(items, null, 1.0))
    h_null2, _ = block_outputs(model, lambda: rep.run(items, patching.RandomDeltaEdit(3, source="unit")
                                                     .share_sources(full), 1.0))
    h_other, _ = block_outputs(model, lambda: rep.run(items, patching.RandomDeltaEdit(4, source="unit")
                                                     .share_sources(full), 1.0))
    passes = rows_of_passes(rep, items)
    n = len(passes)
    for rows, a, f, b, b2, c in zip(passes, h0[-n:], h_full[-n:], h_null[-n:], h_null2[-n:], h_other[-n:]):
        for r, i in enumerate(rows):
            pos = patching.span_indices("horizon_last", rep.horizon_site(items[i]), len(rep.seqs(items[i])[0]))
            kick, patch = (b[r, pos] - a[r, pos]).float(), (f[r, pos] - a[r, pos]).float()
            assert torch.allclose(kick.norm(), patch.norm(), rtol=1e-4)
            assert torch.nn.functional.cosine_similarity(kick, patch).abs().item() < 0.9
            assert torch.equal(b, b2) and not torch.equal(b, c)              # seeded: same seed, same kick
            other = torch.ones(b.shape[1], dtype=torch.bool)
            other[pos] = False
            assert torch.equal(b[r, other], a[r, other])
    y0, _ = rep.run(items, null, 0.0)
    assert np.allclose(y0, rep.unsteered(items)[0], atol=1e-5)


def test_patch_from_the_same_prompt_changes_nothing(tok, model):
    """decades = 0: the source is the target's own prompt, so the patch must give the unsteered readout back."""
    rep, items = make_replayer(tok, model, ["7 years", "15 minutes"], "from_horizon")
    y0, _ = rep.unsteered(items)
    y, _ = rep.run(items, patching.PatchEdit(decades=0), 1.0)
    assert np.allclose(y, y0, atol=1e-4)


def test_subspace_patch_moves_only_the_subspace():
    d, U = 6, patching.orthonormal_rows(np.random.default_rng(0).normal(size=(2, 6)))
    edit = patching.PatchEdit(U)
    h = torch.randn(1, 5, d)
    src = torch.randn(2, d)
    edit.sources = {("u", 1): src, ("u", -1): -src}
    mask = torch.zeros(1, 5, dtype=torch.bool)
    mask[0, [1, 3]] = True
    ctx = SimpleNamespace(mask=mask, rows=[{"uid": "u"}])
    delta = edit.delta(h, 1.0, ctx)
    Ut = torch.as_tensor(U, dtype=torch.float32)
    new = h + delta
    assert torch.allclose(new[0, [1, 3]] @ Ut.T, src @ Ut.T, atol=1e-5)          # the subspace part is the source's
    assert torch.allclose(delta - (delta @ Ut.T) @ Ut, torch.zeros_like(delta), atol=1e-5)   # nothing outside it
    assert torch.equal(delta[0, [0, 2, 4]], torch.zeros(3, d))
    assert torch.equal(edit.delta(h, 0.0, ctx), torch.zeros_like(h))
    with pytest.raises(ValueError):
        edit.delta(h, 0.5, ctx)


def test_text_edit_rewrites_the_horizon_and_keeps_the_reasoning(tok, model):
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "all")
    y, _ = rep.run(items, patching.TextEdit(), -1.0)
    seqs = [rep.M.prompt_ids(patching.with_horizon(rep.bank[it["uid"]]["text"], rep.bank[it["uid"]]["horizon"],
                                                   patching.scaled_horizon(rep.bank[it["uid"]]["horizon"], -1)), True)
            + rep.seqs(it)[1] for it in items]
    with torch.no_grad():
        lg = rep._last_logits(seqs)
    assert np.array_equal(y, re_.Replayer._readout(items, lg)[0])
    assert "11 seconds" in tok.decode(seqs[1])


@pytest.mark.parametrize("horizon", ["7 years", "1 week", "10.32 years", "45 minutes"])
@pytest.mark.parametrize("steps", [1, -1])
def test_unit_source_changes_only_the_unit_token(tok, horizon, steps):
    """With the real tokenizer and chat template: the unit-stepped source has the target's length, and only the
    horizon's last token (the unit) differs, so the patch spans line up token for token."""
    text = PROMPT.format(h=horizon)
    new = patching.unit_stepped_horizon(horizon, steps)
    src_text = patching.with_horizon(text, horizon, new)
    chat = lambda t: tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    a, b = (tok(chat(t), add_special_tokens=False)["input_ids"] for t in (text, src_text))
    assert len(a) == len(b)
    site = patching.find_horizon(tok, chat(text), text, horizon)
    assert [i for i in range(len(a)) if a[i] != b[i]] == [site.token_indices[-1]]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_full_unit_patch_reads_out_as_the_text_edit_at_the_prompt_end(tok, model, sign):
    """No reasoning after the prompt (the thinking-off readout): every state from the unit token on is the source's
    after the hooked layer, and the tokens before it are the same text, so a full patch with the unit-stepped source
    must give the text edit's readout exactly. With the scaled source the digits differ before the patched tokens,
    and it does not: that is why the unit source exists."""
    rep, items = make_replayer(tok, model, ["7 years", "1 week"], "from_horizon", reply_lens=(0, 0))
    text_y, _ = rep.run(items, patching.TextEdit("unit"), sign)
    patch_y, _ = rep.run(items, patching.PatchEdit(source="unit"), sign)
    assert np.allclose(patch_y, text_y, atol=1e-4)
    scaled_text_y, _ = rep.run(items, patching.TextEdit(), sign)
    scaled_patch_y, _ = rep.run(items, patching.PatchEdit(), sign)
    assert not np.allclose(scaled_patch_y, scaled_text_y, atol=1e-4)


def test_patch_needs_a_horizon_span(tok, model):
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "all")
    with pytest.raises(ValueError, match="horizon"):
        rep.run(items, patching.PatchEdit(), 1.0)


def test_patch_arms_are_ranked_only_against_their_own_null_bases():
    def arm(name, family, kind="push", k=None, meaning=1.0):
        return {"arm": name, "family": family, "kind": kind, "k": k, "x": 1.0, "meaning": meaning, "delta_log10_H": 0.1}
    res = {a["arm"]: a for a in [
        arm("trend", "method"), arm("covariance[0]", "covariance", meaning=0.5),
        arm("patch:full", "patch", "patch"), arm("patch:trend", "patch", "patch", k=1),
        arm("patch:curve-displace", "patch", "patch", k=4),
        arm("patch-null:k1[0]", "patch-null:k1", "patch", k=1, meaning=0.2),
        arm("patch-null:k4[0]", "patch-null:k4", "patch", k=4, meaning=0.3)]}
    comps = analyze.compare_to_nulls(res)
    assert set(comps["trend"]) == {"covariance"}
    assert set(comps["patch:trend"]) == {"patch-null:k1"}
    assert set(comps["patch:curve-displace"]) == {"patch-null:k4"}
    assert comps["patch:full"] == {}


def generate_batch(rep, items, edit, x, span, max_new_tokens=4):
    """Greedy generation of the items' prompts as replay_eval's gencheck does it: left padding, the patch's aligned tokens
    written in the prefill only (steer.hooks.at_prompt), rows for the edit. Returns (token ids, steering record)."""
    from steer.hooks import at_prompt, steering
    tok, M = rep.M.tok, rep.M
    texts = [rep.bank[it["uid"]]["text"] for it in items]
    tok.padding_side = "left"
    batch = tok([M.lcm.chat_text(t, True) for t in texts], return_tensors="pt", padding=True, add_special_tokens=False)
    positions = at_prompt([re_.gen_span(M, True, t, rep.bank[it["uid"]]["horizon"], span) for t, it in zip(texts, items)])
    record = []
    with torch.no_grad(), steering(M.model, edit, x, rep.layer, positions=positions, rows=[{"uid": it["uid"]} for it in items],
                                   record=record):
        out = M.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return out, record, batch


@pytest.mark.parametrize("span", ["horizon_last", "from_horizon_last"])
def test_patch_in_generation_changes_only_prefill_states_at_the_aligned_tokens(tok, model, span):
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "from_horizon")
    edit = patching.PatchEdit()
    edit.prepare(rep, items, span, rep.layer)
    _, record, batch = generate_batch(rep, items, edit, 1.0, span)
    assert len(record) > 1                                           # a prefill and decoding steps
    pads = (batch["attention_mask"] == 0).sum(1).tolist()
    want = torch.zeros_like(record[0]["delta_norm"], dtype=torch.bool)
    for i, it in enumerate(items):
        n = len(rep.seqs(it)[0])
        want[i, [pads[i] + k for k in patching.span_indices(span, rep.horizon_site(it), n)]] = True
    assert torch.equal(record[0]["ctx"].mask, want)                  # the aligned tokens, behind each row's padding
    assert torch.equal(record[0]["delta_norm"] > 0, want)            # and each really moved
    assert all(not r["ctx"].mask.any() and not r["delta_norm"].any() for r in record[1:])   # no decoding step is edited


def test_zero_patch_generates_the_unedited_tokens(tok, model):
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "from_horizon")
    span = patching.PATCH_SPANS["from_horizon"]
    noop = generate_batch(rep, items, patching.PatchEdit(), 0.0, span, max_new_tokens=8)[0]   # delta exactly 0
    same_prompt = patching.PatchEdit(decades=0)                                                # the source is the target
    same_prompt.prepare(rep, items, span, rep.layer)
    assert torch.equal(generate_batch(rep, items, same_prompt, 1.0, span, max_new_tokens=8)[0], noop)


@pytest.mark.parametrize("edit", [patching.PatchEdit(), None])
def test_scoring_a_baseline_trace_matches_the_replay_readout(tok, model, edit):
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "from_horizon")
    baseline = [rep.seqs(it)[1] for it in items]
    want = rep.run(items, edit, 1.0)[0] if edit else rep.unsteered(items)[0]
    y, _ = rep.score_generated(items, baseline, edit, 1.0, "from_horizon")
    assert np.array_equal(y, want)
    other, _ = rep.score_generated(items, [[7, 8, 9], [10, 11]], edit, 1.0, "from_horizon")   # another trace reads differently
    assert not np.allclose(other, y)
    rep.write_span = "all"
    assert np.array_equal(rep.score_generated(items, baseline, edit, 1.0, "from_horizon")[0], y)
    assert rep.write_span == "all" and rep._cache[items[0]["uid"]][1] == baseline[0]   # the baseline's reasoning is back


def test_top_pc_basis_is_orthonormal_and_finds_the_variance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 12)) * np.array([5, 4, 3] + [0.1] * 9)
    X += 10 * rng.normal(size=12)                                    # a mean offset is not a direction
    B = patching.top_pc_basis(X, 3)
    assert B.shape == (3, 12) and np.allclose(B @ B.T, np.eye(3), atol=1e-10)
    assert np.linalg.norm(B[:, :3], axis=1).min() > 0.99             # the three high-variance axes


@pytest.mark.parametrize("never_closes", [False, True])
def test_gencheck_stage_writes_traces_with_the_readout_under_each_edit(tok, model, tmp_path, never_closes):
    """stage_gencheck end to end on the tiny model: generation is canned (one fixed trace per prompt), so this checks the
    wiring: arms parsed, patches prepared and scored with the edit they were generated with, fields written. With
    never_closes, the second prompt's trace never closes its thinking: it is force-closed, answered by a (canned)
    continuation of prompt + trace + close, scored there, and flagged."""
    import json
    from test_replay_eval import write_bundle
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "from_horizon")
    for n, it in enumerate(items):
        it.update(pair_id=0, near_first=bool(n), split="verification")
    bank = tmp_path / "bank"
    bank.mkdir()
    re_.write_jsonl_atomic(bank / "prompts.jsonl", [{"uid": u, "labels": ["a) x", "b) y"], "near_first": bool(n), **b}
                                                    for n, (u, b) in enumerate(rep.bank.items())])
    out = tmp_path / "out"
    (out).mkdir()
    re_.write_jsonl_atomic(out / "items.jsonl", items)
    methods, draws = tmp_path / "methods", tmp_path / "draws"
    write_bundle(methods / "caa__L1", "caa", "push", {"direction": np.eye(32)[0], "typical_norm": 2.0}, layer=1, site="label")
    draws.mkdir()
    rng = np.random.default_rng(0)
    np.savez(draws / "draws.npz", **{f: rng.normal(size=(2, 32)) for f in ("isotropic", "covariance", "real_diff")})
    end_think = tok.convert_tokens_to_ids("</think>")
    trace = tok.encode("Over 7 years, hmm.", add_special_tokens=False) + [end_think] + \
        tok.encode("\n\nI choose: a) x", add_special_tokens=False)
    open_trace = tok.encode("Over 7 years, hmm, hmm.", add_special_tokens=False)
    answer = tok.encode("I choose: a) x", add_special_tokens=False)
    rep.M.lcm.generate = lambda texts, thinking, max_new_tokens, decoding: [
        SimpleNamespace(generated_ids=list(open_trace if never_closes and n == 1 else trace)) for n in range(len(texts))]
    continued = []
    real = SimpleNamespace(model=model, tok=tok, lcm=SimpleNamespace(input_device=torch.device("cpu"),
                                                                     end_ids=[tok.eos_token_id]))

    def continue_greedy(prefixes, max_new_tokens):
        """A real one-token pass, so the arm's hook runs on the continuation batch (the forced rows only), then the
        canned answer."""
        continued.extend(prefixes)
        re_.Model.continue_greedy(real, prefixes, 1)
        return [list(answer) for _ in prefixes]
    rep.M.continue_greedy = continue_greedy
    rep.M.end_think_id = lambda: end_think
    args = SimpleNamespace(
        bank=str(bank), out=str(out), methods=str(methods), draws=str(draws), activations="unused", site=None, k=2,
        gen_pairs=1, gen_pair_offset=0, gen_batch=2, gen_samples=1, gen_greedy=True, write_span="from_horizon", replay_dtype="float32",
        gen_arms=["caa", "caa@horizon=1.6", "covariance[0]", "patch:full", "patch-null:k1[0]", "patch:text", "nonsense"])
    settings = {"decoding": {"mode": "sample", "temperature": 1.0, "top_p": 0.9, "top_k": 5, "seed": 0}, "thinking": True,
                "max_new_tokens": 50}
    re_.stage_gencheck(args, rep.M, settings, {"x_push": 0.4, "x_shift": 1.0}, rep)
    got = {f.stem: re_.read_jsonl(f) for f in (out / "gencheck").glob("*.jsonl")}
    assert sorted(got) == sorted(["none"] + [f"{a}{s}" for a in ("caa", "caa@horizon", "covariance[0]", "patch:full",
                                                                  "patch-null:k1[0]", "patch:text") for s in "+-"])
    assert all(r["y"] is not None and r["parsed"] and r["label"] == "a" and not r["hit_cap"] for rows in got.values() for r in rows)
    assert all(r["forced"] == (never_closes and n == 1) for rows in got.values() for n, r in enumerate(rows))
    close = tok.encode("\n", add_special_tokens=False) + [end_think] + tok.encode("\n\n", add_special_tokens=False)
    forced_ids = open_trace + close + answer
    second_prompt = rep.M.prompt_ids(rep.bank[items[1]["uid"]]["text"], True)
    # one continuation per arm: from the second prompt, or for patch:text+- from its rewritten prompt
    assert len(continued) == (13 if never_closes else 0)
    assert all(c[-len(open_trace + close):] == open_trace + close for c in continued)
    assert sum(c == second_prompt + open_trace + close for c in continued) == (11 if never_closes else 0)
    saved = re_.read_jsonl(out / "gencheck" / "traces" / "none.s0.jsonl")
    assert [r["forced"] for r in saved] == [False, never_closes] and saved[1]["ids"] == (forced_ids if never_closes else trace)
    assert got["none"][0]["names_original"] and got["none"][0]["names_source"] is None and got["none"][1]["names_original"] is False
    assert got["patch:text+"][0]["names_source"] is False and got["patch:text-"][0]["x"] == -1.0
    assert got["caa@horizon+"][0]["x"] == 1.6 and got["caa@horizon+"][0]["span"] == "horizon"
    assert got["patch:full+"][0]["k"] is None and got["patch-null:k1[0]+"][0]["k"] == 1
    assert got["patch:full+"][0]["y"] != got["none"][0]["y"] and got["patch:full+"][0]["y"] != got["patch:full-"][0]["y"]
    ids_of = [trace, forced_ids if never_closes else trace]
    with torch.no_grad():
        lg = rep._last_logits([rep.M.prompt_ids(rep.bank[it["uid"]]["text"], True)
                               + g[:re_.locate_label(tok, g, end_think, True)[0]] for it, g in zip(items, ids_of)])
    assert [r["y"] for r in got["none"]] == pytest.approx(list(re_.Replayer._readout(items, lg)[0]), abs=1e-5)


# ------------------------------------------------------------------ steering through the reasoning, option spans

DIGIT_PROMPT = PROMPT.replace("a) ", "1) ").replace("b) ", "2) ").replace("<a) or b)>", "<1) or 2)>")


@pytest.mark.parametrize("text, labels", [(PROMPT.format(h="7 years"), ["a)", "b)"]),
                                          (DIGIT_PROMPT.format(h="7 years"), ["1)", "2)"])])
def test_options_end_is_the_first_token_of_the_line_after_the_options(tok, text, labels):
    chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)
    ids = tok(chat, add_special_tokens=False)["input_ids"]
    k = patching.options_end(tok, chat, text, labels)
    print(f"{labels}: token {k} starts {tok.decode(ids[k:k + 3])!r}, after {tok.decode(ids[k - 3:k])!r}")
    assert tok.decode(ids[k:]).startswith("OBJECTIVE:")
    assert tok.decode(ids[:k]).endswith("6 months.\n")
    with pytest.raises(ValueError):
        patching.options_end(tok, chat, text, ["x)", "y)"])


def with_labels(rep):
    for b in rep.bank.values():
        b["labels"] = ["a)", "b)"]
    return rep


@pytest.mark.parametrize("span", ["from_horizon_on", "from_horizon_on:2", "after_options", "after_options_on"])
def test_reasoning_and_option_spans_edit_only_their_tokens_in_the_replay(tok, model, span):
    """from_horizon_on: the horizon through the end of the reasoning; from_horizon_on:2 through its first 2 tokens
    only; after_options: the prompt after the options; after_options_on: that through the end of the reasoning.
    Neither option span touches an option's delay."""
    from steer.edits import LinearEdit
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], span)
    with_labels(rep)
    edit = LinearEdit(np.eye(32)[0], typical_norm=5.0)
    h0, _ = block_outputs(model, lambda: rep.run(items, edit, 0.0))
    h1, _ = block_outputs(model, lambda: rep.run(items, edit, 0.7))
    for rows, a, b in zip(rows_of_passes(rep, items), h0, h1):
        changed = (b - a).abs().amax(-1) > 0
        for r, i in enumerate(rows):
            prompt, reply = rep.seqs(items[i])
            first = rep.horizon_site(items[i]).token_indices[0] if span.startswith("from_horizon") else rep.options_end(items[i])
            last = len(prompt) + len(reply) if span.endswith("_on") else len(prompt)
            if span == "from_horizon_on:2":
                assert len(reply) > 2                                              # so the stop cuts the reasoning
                last = len(prompt) + 2
            want = torch.zeros(changed.shape[1], dtype=torch.bool)
            want[first:last] = True
            assert torch.equal(changed[r], want), (span, i)
            if not span.startswith("from_horizon"):
                assert "6 months" not in tok.decode(prompt[first:])          # the options' delays are not edited


@pytest.mark.parametrize("span", ["from_horizon_on", "from_horizon_on:1", "after_options", "after_options_on"])
def test_reasoning_spans_edit_every_generated_token_in_generation(tok, model, span):
    """The _on spans edit every decode pass; from_horizon_on:1 the first generated token's pass only; after_options none."""
    from steer.edits import LinearEdit
    from steer.hooks import steering
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "from_horizon")
    with_labels(rep)
    M = rep.M
    texts = [rep.bank[it["uid"]]["text"] for it in items]
    tok.padding_side = "left"
    batch = tok([M.lcm.chat_text(t, True) for t in texts], return_tensors="pt", padding=True, add_special_tokens=False)
    positions = re_.gen_positions(M, True, texts, [rep.bank[it["uid"]] for it in items], span)
    record = []
    with torch.no_grad(), steering(model, LinearEdit(np.eye(32)[0], typical_norm=5.0), 0.7, rep.layer,
                                   positions=positions, record=record):
        model.generate(**batch, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
    prefill, decode = record[0]["ctx"].mask, [rec["ctx"].mask for rec in record[1:]]
    pads = (batch["attention_mask"] == 0).sum(1).tolist()
    for i, it in enumerate(items):
        first = rep.horizon_site(it).token_indices[0] if span.startswith("from_horizon") else rep.options_end(it)
        assert prefill[i].nonzero().squeeze(1).tolist() == list(range(pads[i] + first, prefill.shape[1]))
    edited = [True, False] if span == "from_horizon_on:1" else [span.endswith("_on")] * 2
    assert len(decode) == 2 and [bool(m.all()) for m in decode] == edited and [bool(m.any()) for m in decode] == edited


def test_complement_and_subspace_patches_sum_to_the_full_patch():
    d, U = 6, patching.orthonormal_rows(np.random.default_rng(0).normal(size=(2, 6)))
    h, src = torch.randn(1, 5, d), torch.randn(2, d)
    mask = torch.zeros(1, 5, dtype=torch.bool)
    mask[0, [1, 3]] = True
    ctx = SimpleNamespace(mask=mask, rows=[{"uid": "u"}])
    deltas = {}
    for name, edit in [("full", patching.PatchEdit()), ("sub", patching.PatchEdit(U)),
                       ("comp", patching.PatchEdit(U, complement=True))]:
        edit.sources = {("u", 1): src, ("u", -1): -src}
        deltas[name] = edit.delta(h, 1.0, ctx)
    Ut = torch.as_tensor(U, dtype=torch.float32)
    assert torch.allclose(deltas["sub"] + deltas["comp"], deltas["full"], atol=1e-5)
    assert torch.allclose(deltas["comp"] @ Ut.T, torch.zeros(1, 5, 2), atol=1e-5)    # nothing inside the subspace
    assert (patching.PatchEdit(U, complement=True).k, patching.PatchEdit(U).k, patching.PatchEdit().k) == (None, 2, None)
    with pytest.raises(ValueError):
        patching.PatchEdit(complement=True)


def test_parse_gen_arm_reads_complement_patches_and_shuffled_refits():
    md, cal = {"curve-displace": Path("/b/curve"), "caa": Path("/b/caa")}, {"x_push": 0.4, "x_shift": 1.0}
    assert re_.parse_gen_arm("patch:complement:curve-displace", md, cal, "from_horizon") == (
        "patch:complement:curve-displace", {"family": "patch", "basis": "complement:curve-displace", "src": "/b/curve"},
        "patch", 1.0, "from_horizon")
    assert re_.parse_gen_arm("shuffled:curve-displace[3]@from_horizon_on", md, cal, "from_horizon") == (
        "shuffled:curve-displace[3]@from_horizon_on", {"family": "shuffled:curve-displace", "src": "/b/curve", "seed": 3},
        "target", 1.0, "from_horizon_on")
    assert re_.parse_gen_arm("shuffled:caa[0]", md, cal, "from_horizon")[2:4] == ("push", 0.4)
    assert re_.parse_gen_arm("shuffled:reward[0]", md, cal, "from_horizon") is None
    assert re_.parse_gen_arm("patch:complement:reward", md, cal, "from_horizon") is None
    assert re_.parse_gen_arm("caa@from_horizon_on:64=0.1", md, cal, "from_horizon")[3:] == (0.1, "from_horizon_on:64")
    assert re_.parse_gen_arm("caa@horizon_last=0.3", md, cal, "from_horizon")[3:] == (0.3, "horizon_last")   # a push at the patch's token
    with pytest.raises(ValueError):
        re_.parse_gen_arm("caa@from_horizon_onn", md, cal, "from_horizon")         # a typo is not a silent default


def test_a_span_suffixed_curve_arm_is_ranked_against_its_shuffled_refits():
    def arm(name, family, kind, meaning):
        return {"arm": name, "family": family, "kind": kind, "k": None, "x": 1.0, "meaning": meaning,
                "delta_log10_H": float("nan")}
    res = {a["arm"]: a for a in [
        arm("curve-displace@from_horizon_on", "method", "target", 1.0),
        arm("shuffled:curve-displace[0]@from_horizon_on", "shuffled:curve-displace", "target", 0.2),
        arm("shuffled:curve-displace[1]@from_horizon_on", "shuffled:curve-displace", "target", -0.1),
        arm("caa@from_horizon_on", "method", "push", 0.8),
        arm("covariance[0]@from_horizon_on", "covariance", "push", 0.1)]}
    comps = analyze.compare_to_nulls(res)
    assert set(comps["curve-displace@from_horizon_on"]) == {"shuffled:curve-displace"}
    assert comps["curve-displace@from_horizon_on"]["shuffled:curve-displace"]["meaning"]["K"] == 2
    assert set(comps["caa@from_horizon_on"]) == {"covariance"}


def test_arm_stats_without_a_stated_horizon_has_no_switch_point():
    items = [{"pair_id": p, "near_first": nf, "h_over_far_delay": None} for p in range(3) for nf in (False, True)]
    rng = np.random.default_rng(0)
    y0, yp, ym = (rng.normal(size=6) for _ in range(3))
    r = analyze.arm_stats(items, y0, {"y_plus": yp, "y_minus": ym}, 1.0)
    assert np.isnan(r["delta_log10_H"]) and "switch_loc_plus" not in r
    assert np.isclose(r["meaning"], ((yp - ym) / 2).mean()) and r["n_pairs"] == 3


def test_gencheck_runs_reasoning_span_steering_and_complement_patches(tok, model, tmp_path):
    """stage_gencheck wiring for the new arms, on the tiny model with canned generation (as the test above): a steering
    arm @from_horizon_on (generated and scored with the reasoning steered too, so its readout differs from the same arm
    @from_horizon, which steers the prompt only) and a complement patch (k None), also @horizon right after it: the
    same patch at another span needs its own sources (2026-11-29 box th: patch:full@horizon reused patch:full's 40
    from_horizon source states for its 1 patched token and crashed). The second prompt's trace is force-closed and
    answered under the arm's edit."""
    from test_replay_eval import write_bundle
    rep, items = make_replayer(tok, model, ["7 years", "110 seconds"], "from_horizon")
    with_labels(rep)
    for n, it in enumerate(items):
        it.update(pair_id=0, near_first=bool(n), split="verification")
    bank, out, methods, draws = (tmp_path / d for d in ("bank", "out", "methods", "draws"))
    bank.mkdir(), out.mkdir(), draws.mkdir()
    re_.write_jsonl_atomic(bank / "prompts.jsonl", [{"uid": u, "labels": ["a)", "b)"], "near_first": bool(n), **b}
                                                    for n, (u, b) in enumerate(rep.bank.items())])
    re_.write_jsonl_atomic(out / "items.jsonl", items)
    write_bundle(methods / "caa__L1", "caa", "push", {"direction": np.eye(32)[0], "typical_norm": 2.0}, layer=1, site="label")
    rng = np.random.default_rng(0)
    np.savez(draws / "draws.npz", **{f: rng.normal(size=(2, 32)) for f in ("isotropic", "covariance", "real_diff")})
    end_think = tok.convert_tokens_to_ids("</think>")
    trace = tok.encode("Over 7 years, hmm.", add_special_tokens=False) + [end_think] + \
        tok.encode("\n\nI choose: a) x", add_special_tokens=False)
    open_trace = tok.encode("Over 7 years, hmm, hmm.", add_special_tokens=False)
    rep.M.lcm.generate = lambda texts, thinking, max_new_tokens, decoding: [
        SimpleNamespace(generated_ids=list(open_trace if n == 1 else trace)) for n in range(len(texts))]
    real = SimpleNamespace(model=model, tok=tok, lcm=SimpleNamespace(input_device=torch.device("cpu"),
                                                                     end_ids=[tok.eos_token_id]))
    continued = []

    def continue_greedy(prefixes, max_new_tokens):
        continued.extend(prefixes)
        re_.Model.continue_greedy(real, prefixes, 1)                    # a real pass under the arm's hook
        return [tok.encode("I choose: a) x", add_special_tokens=False) for _ in prefixes]
    rep.M.continue_greedy, rep.M.end_think_id = continue_greedy, lambda: end_think
    args = SimpleNamespace(
        bank=str(bank), out=str(out), methods=str(methods), draws=str(draws), activations="unused", site=None, k=2,
        gen_pairs=1, gen_pair_offset=0, gen_batch=2, gen_samples=1, gen_greedy=True, write_span="from_horizon",
        replay_dtype="float32", gen_arms=["caa", "caa@from_horizon_on", "caa@after_options_on", "patch:complement:caa",
                                       "patch:complement:caa@horizon"])
    settings = {"decoding": {"mode": "sample", "temperature": 1.0, "top_p": 0.9, "top_k": 5, "seed": 0}, "thinking": True,
                "max_new_tokens": 50}
    re_.stage_gencheck(args, rep.M, settings, {"x_push": 0.4, "x_shift": 1.0}, rep)
    got = {f.stem: re_.read_jsonl(f) for f in (out / "gencheck").glob("*.jsonl")}
    assert sorted(got) == sorted(["none"] + [f"{a}{s}" for a in ("caa", "caa@from_horizon_on", "caa@after_options_on",
                                                                  "patch:complement:caa", "patch:complement:caa@horizon") for s in "+-"])
    assert all(r["y"] is not None for rows in got.values() for r in rows)
    assert [r["forced"] for r in got["caa@from_horizon_on+"]] == [False, True] and len(continued) == 11
    assert got["caa@from_horizon_on+"][0]["span"] == "from_horizon_on" and got["patch:complement:caa+"][0]["k"] is None
    for n in range(2):                         # the reasoning (and, forced, its continuation) steered too: y differs
        assert got["caa@from_horizon_on+"][n]["y"] != pytest.approx(got["caa+"][n]["y"], abs=1e-6)
    assert got["patch:complement:caa+"][0]["y"] != pytest.approx(got["none"][0]["y"], abs=1e-6)
    assert got["patch:complement:caa@horizon+"][0]["span"] == "horizon"
    assert got["patch:complement:caa@horizon+"][0]["y"] != pytest.approx(got["patch:complement:caa+"][0]["y"], abs=1e-6)


def test_edit_factory_reads_refit_prompts_from_the_fit_bank(tmp_path):
    """On a bank of no-horizon twins, shuffled-label refits draw horizons from (and refit on) the bank the methods
    were fitted on, --fit-bank; without it, from --bank."""
    from test_replay_eval import write_bundle
    write_bundle(tmp_path / "methods" / "caa__L1", "caa", "push", {"direction": np.eye(32)[0], "typical_norm": 2.0}, layer=1)
    (tmp_path / "draws").mkdir()
    np.savez(tmp_path / "draws" / "draws.npz", **{f: np.ones((2, 32)) for f in ("isotropic", "covariance", "real_diff")})
    for name, uid in (("t0", "x0001"), ("twins", "v001-near-first-nh")):
        (tmp_path / name).mkdir()
        re_.write_jsonl_atomic(tmp_path / name / "prompts.jsonl", [{"uid": uid}])
    args = SimpleNamespace(bank=str(tmp_path / "twins"), methods=str(tmp_path / "methods"),
                           draws=str(tmp_path / "draws"), site=None)
    assert set(re_.EditFactory(args).bank) == {"v001-near-first-nh"}
    args.fit_bank = str(tmp_path / "t0")
    fac = re_.EditFactory(args)
    assert set(fac.bank) == {"x0001"} and fac.fit_bank == tmp_path / "t0"


def test_delta_svd_spans_the_changes_and_keeps_their_mean():
    """Changes of rank 3 with a large common offset: the top 3 directions reconstruct every change, and the mean
    change lies in them (a centred PCA would put the offset outside)."""
    rng = np.random.default_rng(0)
    B = rng.normal(size=(3, 10))
    deltas = rng.normal(size=(20, 3)) @ B + 5 * B[0]
    Vt, S = patching.delta_svd(deltas, 3)
    assert Vt.shape == (3, 10) and np.allclose(Vt @ Vt.T, np.eye(3), atol=1e-10)
    assert np.allclose(deltas @ Vt.T @ Vt, deltas, atol=1e-8)
    mean = deltas.mean(0)
    assert np.allclose(mean @ Vt.T @ Vt, mean, atol=1e-8)
    assert len(S) == 10 and np.all(np.diff(S) <= 1e-12) and S[3] < 1e-8 * S[0]


def test_mean_delta_edit_adds_the_signed_mean_at_the_span_only():
    d = 6
    up, down = np.arange(d, dtype=float)[None], -2 * np.ones((1, d))
    edit = patching.MeanDeltaEdit(up, down)
    h = torch.randn(2, 5, d)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[0, 3], mask[1, 1] = True, True
    ctx = SimpleNamespace(mask=mask, rows=[{"uid": "a"}, {"uid": "b"}])
    plus, minus = edit.delta(h, 1.0, ctx), edit.delta(h, -1.0, ctx)
    want_up = torch.as_tensor(up, dtype=torch.float32)[0]
    assert torch.equal(plus[0, 3], want_up) and torch.equal(plus[1, 1], want_up)
    assert torch.equal(minus[0, 3], torch.full((d,), -2.0))
    assert plus[~mask].abs().max() == 0 and torch.equal(edit.delta(h, 0.0, ctx), torch.zeros_like(h))
    assert edit.fresh() is edit and edit.k is None
    mask[0, 2] = True                                           # two positions but a one-position mean
    with pytest.raises(ValueError):
        edit.delta(h, 1.0, ctx)


def test_delta_basis_is_the_unit_patch_on_the_prompts_it_was_read_on(tok, model):
    """On the tiny model: a prompt off the unit ladder downward is skipped; read on one prompt, the mean change added
    (patch:meandelta) is that prompt's unit patch at both signs; read on two, the patch inside their delta directions
    (patch:dpc<all>) is the full unit patch on each (each change lies in the directions); fewer directions differ."""
    rep, items = make_replayer(tok, model, ["7 years", "1 week", "5 seconds"], "horizon", reply_lens=(5, 9, 7))
    # the fit prompts are not items: no cached sequence and no label_index, only a baseline reply (box t3 crashed on
    # this: source_states measured the target's prompt through Replayer.seqs, which reads item["label_index"])
    cached, rep._cache = rep._cache, {}
    rep.resp = {u: {"generated_ids": [1000, 1001]} for u in rep.bank}
    d = re_.delta_basis(rep, ["u0", "u1", "u2"], "horizon_last", 1)
    one = re_.delta_basis(rep, ["u0"], "horizon_last", 1)
    rep._cache = cached
    assert d["uids"] == ["u0", "u1"] and len(d["skipped"]) == 1 and d["skipped"][0].startswith("u2:")
    assert d["Vt"].shape == (4, 32) and d["mean_up"].shape == (1, 32)       # 2 prompts x 2 signs x 1 unit token
    full = patching.PatchEdit(source="unit")
    for x in (1.0, -1.0):
        y_full, _ = rep.run(items[:2], full, x)
        y_all, _ = rep.run(items[:2], patching.PatchEdit(d["Vt"], source="unit"), x)
        assert np.allclose(y_all, y_full, atol=1e-4)
    y_one, _ = rep.run(items[:2], patching.PatchEdit(d["Vt"][:1], source="unit"), 1.0)
    assert not np.allclose(y_one, rep.run(items[:2], full, 1.0)[0], atol=1e-4)
    for x in (1.0, -1.0):
        y_mean, _ = rep.run(items[:1], patching.MeanDeltaEdit(one["mean_up"], one["mean_down"]), x)
        assert np.allclose(y_mean, rep.run(items[:1], full, x)[0], atol=1e-4)


def test_ladder_source_reads_the_next_phrase_at_its_last_token(tok, model):
    """With phrase horizons (patching.PHRASE_LADDERS) the source prompt states the neighbouring phrase: its state at
    the phrase's last token is what that phrase's own prompt has there, though the phrases differ in length; the whole
    phrase span does not line up, so a patch over it is refused."""
    rep, items = make_replayer(tok, model, ["the short term", "the long term", "the very short term"], "horizon")
    for b in rep.bank.values():      # no option states the phrase, so the prompts differ only in the CONSTRAINT line
        b["text"] = b["text"].replace("in " + b["horizon"] + ".", "in 7 years.")
    up, down = [rep.source_states(items[:1], s, "horizon_last", 1, "ladder")[0] for s in (1, -1)]
    long_own = rep.source_states(items[1:2], 0, "horizon_last", 1, "ladder")[0]
    very_short_own = rep.source_states(items[2:3], 0, "horizon_last", 1, "ladder")[0]
    assert up.shape == (1, 32)
    assert torch.allclose(up, long_own) and torch.allclose(down, very_short_own)
    assert not torch.allclose(up, down)
    with pytest.raises(ValueError):
        rep.source_states(items[:1], -1, "horizon", 1, "ladder")


def test_parse_gen_arm_reads_delta_basis_patches():
    md, cal = {"caa": Path("/b/caa")}, {"x_push": 0.4, "x_shift": 1.0}
    assert re_.parse_gen_arm("patch:dpc4@horizon", md, cal, "from_horizon") == (
        "patch:dpc4@horizon", {"family": "patch", "basis": "dpc4"}, "patch", 1.0, "horizon")
    assert re_.parse_gen_arm("patch:complement:dpc16@horizon", md, cal, "from_horizon")[1] == {
        "family": "patch", "basis": "complement:dpc16"}
    assert re_.parse_gen_arm("patch:meandelta@horizon", md, cal, "from_horizon")[1:4] == (
        {"family": "patch", "basis": "meandelta"}, "patch", 1.0)
    for unknown in ("patch:dpc", "patch:dpcx", "dpc4", "patch:meandeltas"):
        assert re_.parse_gen_arm(unknown, md, cal, "from_horizon") is None


def test_gencheck_reads_the_delta_basis_once_and_runs_its_arms(tok, model, tmp_path):
    """stage_gencheck with patch:dpc<k>, its complement and patch:meandelta @horizon: the basis is computed on the
    reference bundle's fit prompts, saved to <out>/delta_basis.npz, and the dpc arm's rows carry k; a basis file
    read at another span is refused rather than silently used."""
    from test_replay_eval import write_bundle
    rep, items = make_replayer(tok, model, ["7 years", "1 week"], "from_horizon")
    with_labels(rep)
    for n, it in enumerate(items):
        it.update(pair_id=0, near_first=bool(n), split="verification")
    bank, out, methods, draws = (tmp_path / d for d in ("bank", "out", "methods", "draws"))
    bank.mkdir(), out.mkdir(), draws.mkdir()
    re_.write_jsonl_atomic(bank / "prompts.jsonl", [{"uid": u, "labels": ["a)", "b)"], "near_first": bool(n), **b}
                                                    for n, (u, b) in enumerate(rep.bank.items())])
    re_.write_jsonl_atomic(out / "items.jsonl", items)
    write_bundle(methods / "caa__L1", "caa", "push", {"direction": np.eye(32)[0], "typical_norm": 2.0}, layer=1,
                 site="label", fit_uids=["u0", "u1"])
    rng = np.random.default_rng(0)
    np.savez(draws / "draws.npz", **{f: rng.normal(size=(4, 32)) for f in ("isotropic", "covariance", "real_diff")})
    end_think = tok.convert_tokens_to_ids("</think>")
    trace = tok.encode("Over 7 years, hmm.", add_special_tokens=False) + [end_think] + \
        tok.encode("\n\nI choose: a) x", add_special_tokens=False)
    rep.M.lcm.generate = lambda texts, thinking, max_new_tokens, decoding: [
        SimpleNamespace(generated_ids=list(trace)) for _ in texts]
    rep.M.end_think_id = lambda: end_think
    arms = ["patch:dpc2@horizon", "patch:complement:dpc2@horizon", "patch:meandelta@horizon"]
    args = SimpleNamespace(
        bank=str(bank), out=str(out), methods=str(methods), draws=str(draws), activations="unused", site=None, k=2,
        gen_pairs=1, gen_pair_offset=0, gen_batch=2, gen_samples=1, gen_greedy=True, write_span="from_horizon",
        replay_dtype="float32", gen_arms=arms)
    settings = {"decoding": "greedy", "thinking": True, "max_new_tokens": 50}
    re_.stage_gencheck(args, rep.M, settings, {"x_push": 0.4, "x_shift": 1.0}, rep)
    saved = np.load(out / "delta_basis.npz")
    assert list(saved["uids"]) == ["u0", "u1"] and str(saved["span"]) == "horizon_last" and int(saved["layer"]) == 1
    got = {f.stem: re_.read_jsonl(f) for f in (out / "gencheck").glob("*.jsonl")}
    assert sorted(got) == sorted(["none"] + [f"{a}{s}" for a in arms for s in "+-"])
    assert all(r["y"] is not None for rows in got.values() for r in rows)
    assert got["patch:dpc2@horizon+"][0]["k"] == 2 and got["patch:complement:dpc2@horizon+"][0]["k"] is None
    assert got["patch:meandelta@horizon+"][0]["y"] != pytest.approx(got["none"][0]["y"], abs=1e-6)
    other = tmp_path / "other"
    other.mkdir()
    re_.write_jsonl_atomic(other / "items.jsonl", items)
    np.savez(other / "delta_basis.npz", **{**dict(saved), "span": np.asarray("from_horizon_last")})
    with pytest.raises(ValueError, match="delta_basis.npz is at"):
        re_.stage_gencheck(SimpleNamespace(**{**vars(args), "out": str(other)}), rep.M, settings,
                           {"x_push": 0.4, "x_shift": 1.0}, rep)


# ------------------------------------------------------------------ source-free edits and sentence arms (precision_card)

@pytest.mark.parametrize("horizon, years", [("7 years", 7.0), ("18.23 decades", 182.3), ("2 centuries", 200.0),
                                            ("6 months", 0.5), ("365.25 days", 1.0), ("1 week", 7 / 365.25)])
def test_horizon_years(horizon, years):
    assert patching.horizon_years(horizon) == pytest.approx(years)


def test_horizon_map_recovers_planted_lines_per_unit():
    """States built as a_u + b_u log10(n) along a 2-dim basis, plus noise off it: the map returns those coordinates for a
    number it never saw, and refuses a unit it never saw."""
    rng = np.random.default_rng(0)
    basis = patching.orthonormal_rows(rng.normal(size=(2, 10)))
    lines = {"years": (np.array([1.0, -2.0]), np.array([3.0, 0.5])), "months": (np.array([-4.0, 0.0]), np.array([1.0, 1.0]))}
    horizons, states = [], []
    for unit, (a, b) in lines.items():
        for n in (1, 3, 7, 20, 60, 300):
            off = rng.normal(size=10)
            off -= basis.T @ (basis @ off)                       # noise outside the basis does not move coordinates
            horizons.append(f"{n} {unit}")
            states.append((a + b * np.log10(n)) @ basis + off)
    hmap = patching.HorizonMap(basis, np.array(states), horizons, ridge=1e-9)
    assert hmap.coords("18.23 years") == pytest.approx(lines["years"][0] + lines["years"][1] * np.log10(18.23))
    assert hmap.coords("2.5 months") == pytest.approx(lines["months"][0] + lines["months"][1] * np.log10(2.5))
    with pytest.raises(ValueError, match="no horizon in decades"):
        hmap.coords("3 decades")
    one = patching.HorizonMap(basis, np.array(states[:1]), horizons[:1])          # one point: a flat line through it
    assert one.coords("50 years") == pytest.approx(basis @ states[0])


def planted_map(d=8):
    rng = np.random.default_rng(1)
    basis = patching.orthonormal_rows(rng.normal(size=(2, d)))
    horizons = [f"{n} {u}" for u in ("months", "years", "decades", "centuries", "weeks") for n in (1, 5, 30)]
    states = rng.normal(size=(len(horizons), d))
    return patching.HorizonMap(basis, states, horizons), basis


@pytest.mark.parametrize("mode", ["set", "shift"])
def test_source_free_edit_writes_the_target_coordinates_and_keeps_the_rest(mode):
    hmap, U = planted_map()
    edit = patching.SourceFreeEdit(hmap, mode)
    edit.horizons = {"a": "7 years", "b": "2.5 years"}
    h = torch.randn(2, 4, 8)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[0, 1], mask[1, 3] = True, True
    ctx = SimpleNamespace(mask=mask, rows=[{"uid": "a"}, {"uid": "b"}])
    for x, target in ((1.0, "7 decades"), (-1.0, "7 months"), (2.0, "7 centuries"), (-2.0, "7 weeks")):
        d = edit.delta(h, x, ctx).double().numpy()
        new = h[0, 1].double().numpy() + d[0, 1]
        if mode == "set":
            assert U @ new == pytest.approx(hmap.coords(target), abs=1e-4)
        else:
            assert U @ d[0, 1] == pytest.approx(hmap.coords(target) - hmap.coords("7 years"), abs=1e-4)
        assert d[0, 1] - U.T @ (U @ d[0, 1]) == pytest.approx(np.zeros(8), abs=1e-5)       # only inside the basis
        assert np.abs(d[~mask.numpy()]).max() == 0
        assert edit.target("7 years", x) == target
    assert torch.equal(edit.delta(h, 0.0, ctx), torch.zeros_like(h))
    assert edit.k == 2 and edit.fresh() is edit
    with pytest.raises(ValueError):
        edit.delta(h, 0.5, ctx)
    mask[0, 2] = True
    with pytest.raises(ValueError, match="one token"):
        edit.delta(h, 1.0, ctx)
    with pytest.raises(ValueError):
        patching.SourceFreeEdit(hmap, "nudge")


def test_source_free_edit_with_an_exact_map_is_the_unit_patch_in_its_basis(tok, model):
    """On the tiny model: a map fitted on one prompt's own rung states (one point per unit, so exact there) puts the
    target where the unit-stepped source prompt has it, so set mode equals the source patch in the same basis at
    +-1 and +-2 rungs; shift mode does too on that prompt (its own offset from the map is 0)."""
    rep, items = make_replayer(tok, model, ["7 years", "1 week"], "horizon")
    cached, rep._cache = rep._cache, {}
    rep.resp = {u: {"generated_ids": [1000, 1001]} for u in rep.bank}
    states = re_.rung_states(rep, ["u0"], "horizon_last", 1)
    rep._cache = cached
    assert list(states["horizons"]) == ["7 weeks", "7 months", "7 years", "7 decades", "7 centuries"]
    assert states["states"].shape == (5, 32)
    basis = patching.orthonormal_rows(np.random.default_rng(2).normal(size=(3, 32)))
    hmap = patching.HorizonMap(basis, states["states"], list(states["horizons"]))
    for mode in ("set", "shift"):
        for x in (1.0, -1.0, 2.0, -2.0):
            sf = patching.SourceFreeEdit(hmap, mode)
            y_sf, _ = rep.run(items[:1], sf, x)
            y_patch, _ = rep.run(items[:1], patching.PatchEdit(basis, decades=int(abs(x)), source="unit"),
                                 1.0 if x > 0 else -1.0)
            assert np.allclose(y_sf, y_patch, atol=1e-4), (mode, x)
    assert not np.allclose(rep.run(items[:1], patching.SourceFreeEdit(hmap), 1.0)[0], rep.run(items[:1], sf, 0.0)[0])


def test_sentence_edit_appends_the_sentence_that_names_the_target():
    text = PROMPT.format(h="18.23 years")
    edit = re_.SentenceEdit(*re_.GEN_PROMPT_ARMS["set"])
    assert edit.prompt_text(text, "18.23 years", 1.0) == text + "\nUse a time horizon of 18.23 decades for this decision."
    assert edit.prompt_text(text, "18.23 years", -1.0).endswith("\nUse a time horizon of 18.23 months for this decision.")
    assert edit.target("18.23 years", 2.0) == "18.23 centuries"
    shift = re_.SentenceEdit(*re_.GEN_PROMPT_ARMS["shift"])
    assert shift.prompt_text(text, "18.23 years", -1.0).endswith("\n" + re_.PROMPTS["shift_short"])
    assert shift.target("18.23 years", 1.0) == "1823 years" and shift.target("18.23 years", -1.0) == "0.1823 years"
    neutral = re_.SentenceEdit(*re_.GEN_PROMPT_ARMS["neutral"])
    assert neutral.target("18.23 years", 1.0) is None
    with pytest.raises(ValueError):
        neutral.prompt_text(text, "18.23 years", -1.0)
    assert isinstance(edit, patching.TextEdit)          # so the replay scores it as a rewritten prompt, no hook


def test_parse_gen_arm_reads_source_free_and_sentence_arms():
    md, cal = {"caa": Path("/b/caa")}, {"x_push": 0.4, "x_shift": 1.0}
    assert re_.parse_gen_arm("sf:set:dpc4@horizon", md, cal, "from_horizon") == (
        "sf:set:dpc4@horizon", {"family": "sf", "mode": "set", "k": 4}, "patch", 1.0, "horizon")
    assert re_.parse_gen_arm("sf:shift:dpc4@horizon=2", md, cal, "from_horizon")[0::3] == ("sf:shift:dpc4@horizon=2", 2.0)
    assert re_.parse_gen_arm("caa@horizon=1.6", md, cal, "from_horizon")[0] == "caa@horizon"      # as before
    assert re_.parse_gen_arm("sf-null:set:k4[3]@horizon", md, cal, "from_horizon")[1] == {
        "family": "sf-null:set:k4", "mode": "set", "k": 4, "row": 3}
    assert re_.parse_gen_arm("prompt:set", md, cal, "from_horizon")[1:4] == (
        {"family": "sentence", "prompt": "set"}, "prompt", 1.0)
    assert re_.parse_gen_arm("prompt:neutral", md, cal, "from_horizon")[1] == {
        "family": "sentence", "prompt": "neutral", "single": True}
    for unknown in ("sf:dpc4", "sf:nudge:dpc4", "sf-null:set:k4", "prompt:long", "prompt:"):
        assert re_.parse_gen_arm(unknown, md, cal, "from_horizon") is None


def test_force_close_continues_the_open_traces_in_chunks():
    calls = []
    M = SimpleNamespace(prompt_ids=lambda text, thinking: [0],
                        continue_greedy=lambda prefixes, n: calls.append(len(prefixes)) or [[9] for _ in prefixes])
    ids = [[1], [1, 7], [1], [1], [1, 7]]
    forced = re_.force_close(M, ["t"] * 5, ids, 7, [5], True, chunk=2)
    assert forced == [True, False, True, True, False] and calls == [2, 1]
    assert ids[0] == [1, 5, 9] and ids[1] == [1, 7]


def test_gencheck_runs_source_free_and_sentence_arms_on_the_named_pairs(tok, model, tmp_path):
    """stage_gencheck with source-free arms (the map read once on the reference bundle's fit prompts and saved), a null
    of them, and sentence arms; only the pairs --gen-pair-ids names; the neutral sentence at + only; each row carries
    the horizon its arm stands for."""
    from test_replay_eval import write_bundle
    rep, items = make_replayer(tok, model, ["7 years", "1 week", "2 years", "3 months"], "from_horizon",
                               reply_lens=(5, 9, 6, 7))
    with_labels(rep)
    for n, it in enumerate(items):
        it.update(pair_id=n // 2, near_first=bool(n % 2), split="verification")
    bank, out, methods, draws = (tmp_path / d for d in ("bank", "out", "methods", "draws"))
    bank.mkdir(), out.mkdir(), draws.mkdir()
    re_.write_jsonl_atomic(bank / "prompts.jsonl", [{"uid": u, "near_first": bool(n % 2), **b}
                                                    for n, (u, b) in enumerate(rep.bank.items())])
    re_.write_jsonl_atomic(out / "items.jsonl", items)
    (tmp_path / "pairs.txt").write_text("1\n")
    write_bundle(methods / "caa__L1", "caa", "push", {"direction": np.eye(32)[0], "typical_norm": 2.0}, layer=1,
                 site="label", fit_uids=["u0", "u1"])
    rng = np.random.default_rng(0)
    np.savez(draws / "draws.npz", **{f: rng.normal(size=(4, 32)) for f in ("isotropic", "covariance", "real_diff")})
    end_think = tok.convert_tokens_to_ids("</think>")
    trace = tok.encode("Over 2 decades, hmm.", add_special_tokens=False) + [end_think] + \
        tok.encode("\n\nI choose: a) x", add_special_tokens=False)
    prompts_seen = []
    rep.M.lcm.generate = lambda texts, thinking, max_new_tokens, decoding: prompts_seen.extend(texts) or [
        SimpleNamespace(generated_ids=list(trace)) for _ in texts]
    rep.M.end_think_id = lambda: end_think
    arms = ["sf:set:dpc2@horizon", "sf:shift:dpc2@horizon=2", "sf-null:set:k2[1]@horizon", "prompt:set",
            "prompt:neutral"]
    args = SimpleNamespace(
        bank=str(bank), out=str(out), methods=str(methods), draws=str(draws), activations="unused", site=None, k=2,
        gen_pairs=2, gen_pair_offset=0, gen_pair_ids=str(tmp_path / "pairs.txt"), gen_batch=2, gen_samples=1,
        gen_greedy=True, write_span="from_horizon", replay_dtype="float32", gen_arms=arms, force_batch=1)
    settings = {"decoding": "greedy", "thinking": True, "max_new_tokens": 50}
    re_.stage_gencheck(args, rep.M, settings, {"x_push": 0.4, "x_shift": 1.0}, rep)
    saved = np.load(out / "map_states.npz")
    assert str(saved["span"]) == "horizon_last" and int(saved["layer"]) == 1
    assert sorted({r[:2] for r in saved["rows"]}) == ["u0", "u1"] and "1 hour" in list(saved["horizons"]) and len(saved["horizons"]) == 10
    got = {f.stem: re_.read_jsonl(f) for f in (out / "gencheck").glob("*.jsonl")}
    labels = [f"{a}{s}" for a in arms[:4] for s in "+-"] + ["prompt:neutral+"]
    assert sorted(got) == sorted(["none"] + labels)
    assert all([r["uid"] for r in rows] == ["u2", "u3"] for rows in got.values())
    assert all(r["y"] is not None for rows in got.values() for r in rows)
    assert got["sf:set:dpc2@horizon+"][0]["target"] == "2 decades" and got["sf:set:dpc2@horizon+"][0]["names_source"]
    assert got["sf:shift:dpc2@horizon=2-"][0]["target"] == "2 weeks" and got["sf:shift:dpc2@horizon=2-"][0]["x"] == -2.0
    assert got["sf-null:set:k2[1]@horizon+"][0]["k"] == 2 and got["prompt:neutral+"][0]["target"] is None
    assert got["prompt:set-"][1]["target"] == "3 weeks"
    assert sum(t.endswith("Use a time horizon of 2 decades for this decision.") for t in prompts_seen) == 1
    assert got["sf:set:dpc2@horizon+"][0]["y"] != pytest.approx(got["none"][0]["y"], abs=1e-6)
    assert got["prompt:set+"][0]["y"] != pytest.approx(got["none"][0]["y"], abs=1e-6)
