"""Plato's Key experiment (PlatoKeySpec.md): the map, the prompt positions, and the steering paths on tiny random
models of the real architectures (Gemma 4 with a short sliding window, Qwen3), on CPU."""

import numpy as np
import pytest
import torch

from plato import inputs
from plato.extract import FRACS, forward_states, kept_layers, label_pair
from plato.rotation import fit_key, map_direction, map_states, random_key, shuffled_key
from plato.steer import run_arms

GEMMA, QWEN = "google/gemma-4-31B-it", "Qwen/Qwen3-8B"


def from_cache(load, repo, **kwargs):
    """load(repo, local_files_only=True, **kwargs): these tests never download. A repo missing from the HuggingFace
    cache fails the test (it is not skipped) with the command that caches every repo the tests use."""
    try:
        return load(repo, local_files_only=True, **kwargs)
    except OSError as e:
        error = e                # failed outside the except block, so the report is not the chain of load errors
    pytest.fail(f"tokenizer {repo} not cached; run: python exploratory/jared/tests/cache_tokenizers.py\n"
                f"({type(error).__name__}: {error})", pytrace=False)


# --- the map -------------------------------------------------------------------------------------------------

def planted(n=300, d_a=20, d_b=30, scale=2.5, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    r_true = np.linalg.qr(rng.normal(size=(d_b, d_a)))[0].T          # [d_a, d_b], orthonormal rows
    za = rng.normal(size=(n, d_a)) * np.linspace(1, 3, d_a) + 5
    zb = -2 + scale * (za - za.mean(0)) @ r_true + noise * rng.normal(size=(n, d_b))
    return za, zb, r_true


def test_fit_key_recovers_planted_map():
    za, zb, r_true = planted()
    key = fit_key(za, zb)
    assert np.allclose(key["R"], r_true, atol=1e-4)
    assert np.isclose(key["scale"], 2.5, rtol=1e-4)
    assert np.allclose(map_states(key, za), zb, atol=1e-3)
    d = za[0] - za[1]
    assert np.allclose(map_direction(key, d), zb[0] - zb[1], atol=1e-3)


def test_fit_key_wider_source():
    zb, za, _ = planted(d_a=20, d_b=30)            # source 30 wide, recipient 20 wide
    key = fit_key(za, zb)
    assert key["R"].shape == (30, 20)
    assert np.allclose(map_states(key, za), zb, atol=1e-3)


def test_controls_do_not_recover_map():
    za, zb, _ = planted(noise=0.1)
    rng = np.random.default_rng(1)
    err = lambda k: np.mean((map_states(k, za) - zb) ** 2)
    good = err(fit_key(za, zb))
    for bad in (random_key(fit_key(za, zb), rng), shuffled_key(za, zb, rng)):
        assert err(bad) > 50 * good
        r = bad["R"]
        assert np.allclose(r @ r.T, np.eye(r.shape[0]), atol=1e-6)


# --- prompt and anchor positions ---------------------------------------------------------------------------

@pytest.fixture(scope="module", params=[GEMMA, QWEN])
def tok(request):
    from transformers import AutoTokenizer
    return from_cache(AutoTokenizer.from_pretrained, request.param)


@pytest.fixture(scope="module")
def items():
    return inputs.horizon_items()


def test_sets_and_donors(items):
    by_set = {s: [it for it in items if it["set"] == s] for s in ("S", "N", "I", "SD")}
    assert {s: len(v) for s, v in by_set.items()} == {"S": 471, "N": 157, "I": 288, "SD": 236}
    ids = {it["id"] for it in by_set["S"]}
    assert all(dn["recipient"] in ids for dn in by_set["SD"])
    median = np.median([it["log_h"] for it in by_set["S"]])
    by_id = {it["id"]: it for it in items}
    for dn in by_set["SD"]:
        own = by_id[dn["recipient"]]["log_h"]
        assert (dn["donor_sign"] == 1) == (own < median)
    assert all(it["phrase"] is None and "horizon" not in it["user"].split("CONSTRAINT")[-1] for it in by_set["N"])


def test_item_positions(tok, items):
    for it in items[::7]:
        enc = inputs.encode_item(tok, it)
        ids = enc["ids"]
        assert tok.decode([ids[enc["last"]]]) == ":"
        assert tok.decode(ids[:enc["tail"]]).endswith(it["user"][-20:])
        assert tok.decode([ids[enc["tail"]]]) in ("<turn|>", "<|im_end|>")   # the tail starts at the template
        if it["phrase"] is None:
            assert enc["key"] == -1
        else:
            assert it["phrase"].endswith(tok.decode([ids[enc["key"]]]).strip())


def test_label_pair(tok):
    near, far = label_pair(tok, "a")
    assert (near, far) == tuple(reversed(label_pair(tok, "b")))
    assert tok.decode([near]).strip() == "a"


def test_fact_and_text_anchors(tok):
    rows = inputs.fact_rows()
    for row in rows[:50]:
        enc = inputs.encode_fact(tok, row)
        if tok.bos_token_id is not None:        # Gemma 4's tokenizer does not add it to raw text by itself
            assert enc["ids"][0] == tok.bos_token_id and enc["ids"][1] != tok.bos_token_id
        assert row["subject"].strip().endswith(tok.decode([enc["ids"][enc["key"]]]).strip())
        assert tok.decode([enc["answer"]]).strip() and row["target_true"].strip().startswith(tok.decode([enc["answer"]]).strip())
    for row in inputs.text_rows()[:50]:
        enc = inputs.encode_text(tok, row)
        assert tok.bos_token_id is None or enc["ids"][0] == tok.bos_token_id
        for end, k in zip(row["ends"], enc["keys"]):
            assert k >= 0
            assert row["text"][:end].endswith(tok.decode([enc["ids"][k]]).strip())


# --- steering paths on tiny random models --------------------------------------------------------------------

def tiny_model(name, **overrides):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = from_cache(AutoConfig.from_pretrained, name)
    text = getattr(config, "text_config", config)
    small = dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                 num_hidden_layers=6)
    if text.model_type == "gemma4_text":
        small.update(global_head_dim=32, num_global_key_value_heads=1, sliding_window=8,
                     layer_types=["sliding_attention"] * 2 + ["full_attention"] + ["sliding_attention"] * 2 + ["full_attention"])
    # Rebuilt from a dict: setting attributes on the loaded config would keep its per-layer overrides for 60 layers.
    sized = ("per_layer_config", "layer_types")      # sized for the full model; set above or derived
    fields = {k: v for k, v in text.to_dict().items() if not k.startswith("_") and k not in sized}
    text = type(text)(**{**fields, **small, **overrides})
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(text, dtype=torch.float32).eval()


@pytest.fixture(scope="module", params=[GEMMA, QWEN])
def tiny(request):
    from transformers import AutoTokenizer
    return from_cache(AutoTokenizer.from_pretrained, request.param), tiny_model(request.param)


def test_kept_layers_follow_fracs(tiny):
    _, model = tiny
    assert len(kept_layers(model)) == len(FRACS)
    assert all(1 <= layer < 6 for layer in kept_layers(model))


def test_batched_states_match_single(tiny, items):
    tok, model = tiny
    chosen = items[:3] + items[500:502]
    enc = [inputs.encode_item(tok, it) for it in chosen]
    seqs, pos = [e["ids"] for e in enc], [[e["key"], e["tail"], e["last"]] for e in enc]
    reads = [list(label_pair(tok, it["near_label"])) for it in chosen]
    layers = [2, 4]
    states, picked, _ = forward_states(model, layers, seqs, pos, reads, batch_tokens=10_000)
    for i in range(len(seqs)):
        one, one_picked, _ = forward_states(model, layers, [seqs[i]], [pos[i]], [reads[i]])
        assert np.allclose(states[i], one[0], atol=2e-3)
        assert np.allclose(picked[i], one_picked[0], atol=1e-3)
    assert (states[3:, :, 0] == 0).all()     # N items have no key


@pytest.mark.parametrize("mode", ["add", "replace"])
def test_cached_tail_matches_full_forward(tiny, items, mode):
    tok, model = tiny
    it = items[0]
    enc = inputs.encode_item(tok, it)
    split = enc["tail"] if mode == "add" else enc["key"]
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(20, 64)) * 3          # more rows than one chunk
    labels = label_pair(tok, it["near_label"])
    cached, base_c = run_arms(model, enc["ids"], split, 3, vectors, mode, labels, use_cache=True)
    full, base_f = run_arms(model, enc["ids"], split, 3, vectors, mode, labels, use_cache=False)
    assert np.allclose(cached, full, atol=1e-3) and np.isclose(base_c, base_f, atol=1e-3)
    assert np.abs(full).max() > 1e-3                 # the edits do something
    # the unedited row is the plain forward
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([enc["ids"]])).logits[0, -1]
    assert np.isclose(base_f, float(logits[labels[1]] - logits[labels[0]]), atol=1e-3)


RUN4_RECIPIENTS = ["microsoft/phi-4", "mistralai/Mistral-7B-Instruct-v0.3", "ibm-granite/granite-3.3-8b-instruct",
                   "Qwen/Qwen3-14B", "gemma-2"]


@pytest.mark.parametrize("name", RUN4_RECIPIENTS)
def test_run4_recipients_steer_paths(name):
    """Run 4 (PlatoKeySpec.md §10) swaps into these architectures, untested in runs 1-3: the cached-tail swap and add
    must match full forwards. gemma-2-9b-it's files are not cached here, so its architecture (sliding window, logit
    soft-capping) is built from Gemma2Config and read through Gemma 4's tokenizer."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, Gemma2Config
    if name == "gemma-2":
        tok = from_cache(AutoTokenizer.from_pretrained, GEMMA)
        torch.manual_seed(0)
        config = Gemma2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=16, num_hidden_layers=6, sliding_window=8)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    else:
        # Granite's attention, logit and residual multipliers (1/128, 1/16, 0.22) leave a tiny random model's attention
        # uniform and a swap's effect ~1e-6, too small to show the two paths agree; plain values and a larger init here.
        overrides = {}
        if "granite" in name:
            overrides = dict(attention_multiplier=0.25, logits_scaling=1.0, residual_multiplier=1.0, initializer_range=0.1)
        tok, model = from_cache(AutoTokenizer.from_pretrained, name), tiny_model(name, **overrides)
    item = inputs.horizon_items()[0]
    enc = inputs.encode_item(tok, item)
    assert 0 <= enc["key"] < enc["tail"] < enc["last"]
    labels = label_pair(tok, item["near_label"])
    vectors = np.random.default_rng(0).normal(size=(20, 64)) * 3
    for mode, split in (("replace", enc["key"]), ("add", enc["tail"])):
        cached, base_c = run_arms(model, enc["ids"], split, 3, vectors, mode, labels, use_cache=True)
        full, base_f = run_arms(model, enc["ids"], split, 3, vectors, mode, labels, use_cache=False)
        assert np.allclose(cached, full, atol=1e-3) and np.isclose(base_c, base_f, atol=1e-3)
        assert np.abs(full).max() > 1e-3


# --- the analysis on synthetic outputs -------------------------------------------------------------------------

def write_fake_model(root, name, d, rotation, items, n_facts, n_text, rng):
    """S/N/I states with a planted log-horizon curve, mapped into this model by `rotation` [16, d]."""
    out = root / name
    out.mkdir()
    def embed(log_h):
        z = np.stack([np.cos(log_h), np.sin(log_h), log_h, log_h ** 2 / 10] + [rng.normal(size=log_h.shape) * 3 for _ in range(12)], 1)
        return z @ rotation
    for s in ("S", "N", "I"):
        chosen = [it for it in items if it["set"] == s]
        log_h = np.array([np.nan if it["log_h"] is None else it["log_h"] for it in chosen])
        base = embed(np.nan_to_num(log_h))
        states = np.repeat(np.repeat(base[:, None, None], len(FRACS), 1), 3, 2).astype(np.float16)
        np.savez(out / f"{s}.npz", states=states, logodds=np.nan_to_num(log_h) * 0.5, ids=np.array([it["id"] for it in chosen]),
                 log_h=log_h, regime=np.array([it["regime"] for it in chosen]))
    shared = np.random.default_rng(7)      # the same anchors for every model
    facts = shared.normal(size=(n_facts, 16)) @ rotation
    np.savez(out / "facts.npz", states=np.repeat(facts[:, None], len(FRACS), 1).astype(np.float16), rank=np.zeros(n_facts, int),
             relation=np.array(["P1"] * n_facts), subject=np.array([f"s{i}" for i in range(n_facts)]))
    text = shared.normal(size=(n_text, 16)) @ rotation
    np.savez(out / "text.npz", states=np.repeat(text[:, None], len(FRACS), 1).astype(np.float16), found=np.ones(n_text, bool))
    np.savez(out / "chat.npz", **fake_chat(inputs.chat_anchor_rows(), d, rotation, rng))
    (out / "meta.json").write_text('{"layers": []}')


def test_analysis_on_synthetic_outputs(tmp_path, items):
    from plato import analyze
    rng = np.random.default_rng(0)
    for name, d in (("Ref", 24), ("Other", 30)):
        rotation = np.linalg.qr(rng.normal(size=(d, 16)))[0].T * (1 + d / 10)
        write_fake_model(tmp_path, name, d, rotation, items, 400, 300, rng)
    models = analyze.load_models(tmp_path)
    res_a1 = analyze.a1(models)
    assert res_a1["Ref"]["implied_rho"] > 0.8 and max(res_a1["Ref"]["last"]) > 0.8
    best = {n: res_a1[n]["best_frac"] for n in models}
    res_a2 = analyze.a2(models, best, rng, n_perm=50)
    assert res_a2["Other|Ref"]["rho"] > res_a2["Other|Ref"]["null99"] + 0.3
    res_a3 = analyze.a3(models, "Ref", best["Ref"], "both", rng, n_null=5)
    assert res_a3["Other"]["rho"] > 0.8 and res_a3["Other"]["rho"] > res_a3["Other"]["null_max"] + 0.3
    assert res_a3["Other"]["ceiling_rho_heldout"] > 0.8
    res_chat = analyze.a3(models, "Ref", 0.4, "chat", rng, n_null=5)
    assert res_chat["Other"]["rho"] > 0.8 and res_chat["Other"]["rho"] > res_chat["Other"]["null_max"] + 0.3
    assert res_chat["Other"]["choice"]["retrieval"] > 0.9


def planted_rsa_pair(items, unit_offsets, shared_extra, seed=0, d=20, noise=1.0):
    """Two models' S states that share a linear log-h code and each prompt's content (8 dims, as two models reading
    the same prompts do), optionally unit-word offsets and a per-horizon feature; each model has its own random
    rotation and its own row noise."""
    rng = np.random.default_rng(seed)
    rows = [it for it in items if it["set"] == "S"]
    log_h = np.array([it["log_h"] for it in rows])
    grid, horizon = np.unique(np.round(log_h, 6), return_inverse=True)
    units = np.array([it["phrase"].split()[-1].rstrip("s") for it in rows])
    offset = {u: rng.normal(size=3) * 1.5 for u in np.unique(units)}
    feature = rng.normal(size=(len(grid), 3)) * 1.5
    content = rng.normal(size=(len(rows), 8))
    models = {}
    for name in ("A", "B"):
        latent = np.zeros((len(rows), 15))
        latent[:, 0] = log_h
        latent[:, 7:] = content
        if unit_offsets:
            latent[:, 1:4] = [offset[u] for u in units]
        if shared_extra:
            latent[:, 4:7] = feature[horizon]
        rotation = np.linalg.qr(rng.normal(size=(d, 15)))[0].T          # [15, d], its own per model
        states = latent @ rotation + noise * rng.normal(size=(len(rows), d))
        models[name] = {"S": {"log_h": log_h, "ids": np.array([it["id"] for it in rows]),
                              "states": np.repeat(states[:, None, None], len(FRACS), 1).repeat(3, 2)}}
    return models


@pytest.mark.parametrize("unit_offsets", [False, True])
def test_a2_partial_fails_a_shared_log_h_code(items, unit_offsets):
    """Two models that share only a log-h code, prompt content (and unit-word offsets) pass run 3's free-permutation
    null by far, but not the partial test (p > 0.01 for each of 5 seeds; a calibrated test fails all 5 w.p. 0.95)."""
    from plato import analyze
    for seed in range(5):
        models = planted_rsa_pair(items, unit_offsets=unit_offsets, shared_extra=False, seed=seed)
        res = analyze.a2(models, {"A": FRACS[0], "B": FRACS[0]}, np.random.default_rng(0), n_perm=100)
        pair = res["A|B"]
        assert pair["rho"] > pair["null99"] + 0.3                   # the old test passes trivially
        assert pair["partial_p"] > 0.01
    assert res["models"]["A"]["rsa_logh"] > 0.5
    assert res["units"] == {"day": 4, "hour": 8, "minute": 9, "month": 6, "second": 4, "week": 4, "year": 13}
    assert res["partial_horizons"] == 47                            # "23 months" has 3 prompts


def test_a2_partial_passes_shared_structure_beyond_log_h(items):
    from plato import analyze
    for seed in range(3):
        models = planted_rsa_pair(items, unit_offsets=True, shared_extra=True, seed=seed)
        pair = analyze.a2(models, {"A": FRACS[0], "B": FRACS[0]}, np.random.default_rng(0), n_perm=100)["A|B"]
        assert pair["partial_p"] < 0.01 and pair["partial_rho"] > 0.2


def test_partial_distances_follow_the_states():
    """PartialDesign's Gram-matrix distances equal the residual group centroids' cross-validated distances."""
    from scipy.spatial.distance import squareform
    from plato.analyze import GROUPS, PartialDesign, nuisance_basis
    rng = np.random.default_rng(0)
    rows = [it for it in inputs.horizon_items() if it["set"] == "S"]
    log_h = np.round([it["log_h"] for it in rows], 6)
    x = rng.normal(size=(len(rows), 6))
    design = PartialDesign(log_h)
    basis = nuisance_basis(design.grid, design.units)
    group = lambda g: np.stack([x[np.flatnonzero(log_h == h)[g::GROUPS]].mean(0) for h in design.grid])
    r1, r2 = (c - basis @ (basis.T @ c) for c in (group(0), group(1)))
    i, j = 3, 30
    raw = (r1[i] - r1[j]) @ (r2[i] - r2[j])
    n1, n2 = design.sizes[0], design.sizes[1]
    expected = raw / np.sqrt((1 / n1[i] + 1 / n1[j]) * (1 / n2[i] + 1 / n2[j]))
    assert np.isclose(squareform(design.distances(x @ x.T, 0, 1))[i, j], expected)


def test_within_unit_permutation_stays_inside_units():
    from plato.analyze import within_unit_permutation
    units = np.array(list("aaabbcccc"))
    perms = [within_unit_permutation(units, np.random.default_rng(s)) for s in range(20)]
    assert all((units[p] == units).all() and sorted(p) == list(range(9)) for p in perms)
    assert any((p != np.arange(9)).any() for p in perms)


# --- chat-anchor keys (PlatoKeySpec.md §9) -------------------------------------------------------------------

def test_random_key_matches_the_key_gain():
    za, zb, _ = planted(noise=0.1)
    rng = np.random.default_rng(2)
    rotation = fit_key(za, zb)
    assert np.isclose(random_key(rotation, rng)["scale"], rotation["scale"])
    from plato.keys import fit_linear
    linear = fit_linear(za, zb, 1e-6)
    control = random_key(linear, rng)
    gain = lambda k: np.linalg.norm(k["scale"] * k["R"]) / np.sqrt(min(k["R"].shape))
    assert np.isclose(gain(control), gain(linear))


def test_fit_linear_recovers_planted_linear_map():
    from plato.keys import fit_linear
    rng = np.random.default_rng(3)
    za = rng.normal(size=(500, 20)) + 3
    w = rng.normal(size=(20, 30))
    zb = 1 + (za - za.mean(0)) @ w
    key = fit_linear(za, zb, 1e-8)
    assert np.allclose(key["R"], w, atol=1e-3)
    assert np.allclose(map_states(key, za), zb, atol=1e-2)
    assert np.allclose(map_direction(key, za[0] - za[1]), zb[0] - zb[1], atol=1e-2)


def test_chat_anchor_rows():
    rows = inputs.chat_anchor_rows()
    assert len(rows) == inputs.CHAT_FACTS + inputs.CHAT_PASSAGES
    assert len({r["id"] for r in rows}) == len(rows)
    assert rows == inputs.chat_anchor_rows()          # fixed by seed
    for r in rows:
        assert len(r["ends"]) == inputs.CHAT_WORD_ANCHORS and r["user"].endswith(inputs.ACTION_AND_FORMAT)
        content = r["user"].split("\nOBJECTIVE")[0]
        assert not inputs.TIME_WORDS.search(content.split("TASK: Choose")[0].split("\na)")[0])
        assert all(not r["user"][e - 1].isspace() and (e == len(r["user"]) or r["user"][e].isspace()) for e in r["ends"])
    train = sum(inputs.is_train_chat(r["id"]) for r in rows)
    assert 0.75 < train / len(rows) < 0.85


def test_chat_anchor_positions(tok):
    for row in inputs.chat_anchor_rows()[::97]:
        enc = inputs.encode_chat_anchor(tok, row)
        ids, keys = enc["ids"], enc["keys"]
        assert len(keys) == len(inputs.CHAT_POSITIONS)
        for end, k in zip(row["ends"], keys[:4]):
            if k >= 0:
                assert row["user"][:end].endswith(tok.decode([ids[k]]).strip())
        assert sum(k >= 0 for k in keys[:4]) >= 2
        assert tok.decode([ids[keys[4]]]) in ("<turn|>", "<|im_end|>")
        assert keys[5] == len(ids) - 1 and tok.decode([ids[keys[5]]]) == ":"


def fake_chat(rows, d, rotation, rng, noise=0.05):
    """chat.npz contents with anchors planted through `rotation` [16, d]; one shared source of anchors."""
    from plato.extract import CHAT_FRACS
    shared = np.random.default_rng(11)
    base = shared.normal(size=(len(rows), 6, 16))
    states = base @ rotation + noise * rng.normal(size=(len(rows), 6, d))
    states[::10, 0] = 0                                # a missing word end
    return {"states": np.repeat(states[:, None], len(CHAT_FRACS), 1).astype(np.float16),
            "fracs": np.array(CHAT_FRACS), "ids": np.array([r["id"] for r in rows]),
            "positions": np.array(inputs.CHAT_POSITIONS), "b_minus_a": np.zeros(len(rows))}


def test_chat_key_choice_on_synthetic_anchors():
    from plato import keys
    rows = inputs.chat_anchor_rows()
    rng = np.random.default_rng(4)
    rot_a = np.linalg.qr(rng.normal(size=(24, 16)))[0].T * 3
    rot_b = np.linalg.qr(rng.normal(size=(30, 16)))[0].T * 5
    src, rec = {"chat": fake_chat(rows, 24, rot_a, rng)}, {"chat": fake_chat(rows, 30, rot_b, rng)}
    za, zb = keys.chat_pairs(src, rec, 0.4, keys.SUBSETS["all"], train=True)
    assert za.shape[1] == 24 and zb.shape[1] == 30 and za.any(1).all()
    chosen = keys.choose(src, rec, 0.4, "last")
    assert chosen["choice"]["retrieval"] > 0.95
    assert len(chosen["table"]) == len(keys.SUBSETS) * (1 + len(keys.RIDGE))
    scrambled = {"chat": {**rec["chat"], "states": rec["chat"]["states"][rng.permutation(len(rows))]}}
    assert keys.choose(src, scrambled, 0.4, "last")["choice"]["retrieval"] < 0.05


def test_chat_states_on_a_tiny_model(tiny, tmp_path, monkeypatch):
    from plato import extract
    tok, model = tiny
    rows = inputs.chat_anchor_rows()[::200]
    monkeypatch.setattr(inputs, "chat_anchor_rows", lambda: rows)
    extract.run_chat(tok, model, kept_layers(model), tmp_path)
    z = np.load(tmp_path / "chat.npz")
    assert z["states"].shape == (len(rows), len(extract.CHAT_FRACS), 6, 64)
    for i, row in enumerate(rows):
        missing = [k < 0 for k in inputs.encode_chat_anchor(tok, row)["keys"]]
        assert all((z["states"][i, :, p] == 0).all() == miss for p, miss in enumerate(missing))


# --- run 4's box driver (PlatoKeySpec.md §10) ------------------------------------------------------------------

def run_driver4(tmp_path, out):
    import os
    import subprocess
    import time
    from pathlib import Path
    driver = Path(__file__).resolve().parents[1] / "plato" / "box_driver4.sh"
    env = {**os.environ, "DRY_RUN": "1", "PLATO_OUT": str(out), "PLATO_MODELS": str(tmp_path / "models"),
           "PLATO_PYTHON": "python", "HF_HOME": str(tmp_path / "hf")}
    return subprocess.run(["bash", str(driver), str(int(time.time()) + 3 * 3600)], env=env, capture_output=True,
                          text=True, timeout=120)


def test_box_driver4_dry_run_wiring_and_resume(tmp_path):
    out = tmp_path / "plato5"
    first = run_driver4(tmp_path, out)
    assert first.returncode == 0, first.stdout + first.stderr
    dry = [line for line in first.stdout.splitlines() if line.startswith("DRY: ")]
    extracts = [line for line in dry if "-m plato.extract" in line]
    steers = [line for line in dry if "-m plato.steer" in line]
    names = ["Qwen3-8B", "gemma-2-9b-it", "phi-4", "Mistral-7B-Instruct-v0.3", "granite-3.3-8b-instruct", "Qwen3-14B"]
    assert [line.split("--model ")[1].split()[0] for line in extracts] == [str(tmp_path / "models" / n) for n in names]
    assert all(f"--out {out} --sets facts,text,chat,S,N,I,SD > {out}/logs/extract_" in line for line in extracts)
    expected = [(n, key) for n in names[1:] for key in ("text", "chat")]
    assert [(line.split("--recipient ")[1].split()[0].split("/")[-1], line.split("--key ")[1].split()[0])
            for line in steers] == expected
    assert all(f"--out {out} --source Qwen3-8B" in line and "--b1-only --deadline" in line for line in steers)
    assert "plato4" not in first.stdout
    assert dry[-1].startswith(f"DRY: timeout 1800 python -m plato.analyze {out} --skip-a3")
    assert len(list((out / "done").iterdir())) == 6 + 10
    assert not list((tmp_path / "models").iterdir())               # every model dropped after use
    again = run_driver4(tmp_path, out)                              # resumed: nothing left but the analysis
    assert again.returncode == 0
    assert [line for line in again.stdout.splitlines() if line.startswith("DRY: ")] == [dry[-1]]


def test_box_driver4_refuses_run3_results(tmp_path):
    assert run_driver4(tmp_path, tmp_path / "plato4").returncode == 2


# --- the verified ModelScope fetch ---------------------------------------------------------------------------

def test_fetch_file_filter_and_git_blob_id():
    import subprocess
    from plato.fetch import git_blob_id, wanted
    assert wanted("model-00001-of-00005.safetensors") and wanted("tokenizer_config.json") and wanted("chat_template.jinja")
    assert not wanted("consolidated.safetensors") and not wanted("original/model.safetensors") and not wanted("README.md")
    data = b'{"a": 1}\n'
    expected = subprocess.run(["git", "hash-object", "--stdin"], input=data, capture_output=True, check=True).stdout
    assert git_blob_id(data) == expected.decode().strip()


def test_anchor_rows_drop_states_past_float16_range():
    from plato.steer import anchor_rows
    rng = np.random.default_rng(0)
    n, d = 6, 4
    states = rng.normal(size=(n, 2, d)).astype(np.float16)
    overflowed = states.copy()
    overflowed[2, 1, 0] = np.inf                       # row 2 overflowed at depth 1 only
    src = {"text": {"found": np.ones(n, bool), "states": overflowed}}
    rec = {"text": {"found": np.ones(n, bool), "states": states}}
    za, zb = anchor_rows(src, rec, "text", 1)
    assert len(za) == len(zb) == n - 1 and np.isfinite(za).all()
    assert (zb == np.delete(states[:, 1], 2, axis=0)).all()
    za, _ = anchor_rows(src, rec, "text", 0)           # the row is kept at a depth where it is finite
    assert len(za) == n


def test_array_cache_reads_on_demand_within_budget(tmp_path):
    from plato.analyze import ArrayCache, LazyNpz
    for name in ("a", "b"):
        np.savez(tmp_path / f"{name}.npz", x=np.full(1000, ord(name), np.float64), y=np.arange(3))
    cache = ArrayCache(budget=12_000)                  # room for one 8 kB array, not two
    a, b = LazyNpz(tmp_path / "a.npz", cache), LazyNpz(tmp_path / "b.npz", cache)
    assert "x" in a and "z" not in a and not cache.arrays
    assert a["x"][0] == ord("a") and b["x"][0] == ord("b")
    assert list(cache.arrays) == [(tmp_path / "b.npz", "x")]
    assert (a["y"] == np.arange(3)).all() and a["x"][0] == ord("a")


def test_a3_null_matches_random_keys():
    """A3 scores random keys as random directions: exact per key, and the same distribution over keys."""
    from scipy.stats import ks_2samp, spearmanr
    from plato.analyze import decode, random_key_rhos
    from plato.probe import fit_probe
    from plato.rotation import fit_key, random_key
    rng = np.random.default_rng(0)
    n, d_a, d_b = 200, 12, 16
    log_h = rng.normal(size=n)
    zb = np.outer(log_h, rng.normal(size=d_b)) + rng.normal(size=(n, d_b))
    za = np.outer(log_h, rng.normal(size=d_a)) + rng.normal(size=(n, d_a))
    mean, probe = fit_probe(zb, log_h)
    key = fit_key(za, zb)
    score = lambda k: spearmanr(decode(probe, mean, map_states(k, za)), log_h)[0]
    k = random_key(key, rng)
    assert np.isclose(score(k), spearmanr(za @ (k["R"] @ probe.coef_), log_h)[0])
    by_keys = [score(random_key(key, rng)) for _ in range(400)]
    by_directions = random_key_rhos(za, log_h, rng, 400)
    assert ks_2samp(by_keys, by_directions).pvalue > 0.01


# --- run 5: B1 against many null keys (PlatoKeySpec.md §11) -------------------------------------------------------

def test_run_arms_chunk_size_does_not_change_effects(tiny, items):
    tok, model = tiny
    enc = inputs.encode_item(tok, items[0])
    vectors = np.random.default_rng(0).normal(size=(40, 64)) * 3
    labels = label_pair(tok, items[0]["near_label"])
    small, _ = run_arms(model, enc["ids"], enc["key"], 3, vectors, "replace", labels, use_cache=True, chunk=4)
    large, _ = run_arms(model, enc["ids"], enc["key"], 3, vectors, "replace", labels, use_cache=True, chunk=64)
    assert small.shape == large.shape == (40,) and np.allclose(small, large, atol=1e-3)


def test_null_key_vectors_random_then_shuffled():
    from plato.rotation import fit_key, map_states, shuffled_key
    from plato.steer import null_key_vectors
    rng = np.random.default_rng(0)
    za = rng.normal(size=(300, 12))
    zb = za @ np.linalg.qr(rng.normal(size=(16, 12)))[0].T + 0.01 * rng.normal(size=(300, 16))
    key = fit_key(za, zb)
    donors = rng.normal(size=(5, 12))
    vectors = null_key_vectors(key, lambda r: shuffled_key(za, zb, r), donors, 3, np.random.default_rng(1), "cpu")
    assert vectors.shape == (6, 5, 16) and vectors.dtype == np.float32
    mapped = map_states(key, donors)
    cos = [np.mean(np.sum(v * mapped, 1) / np.linalg.norm(v, axis=1) / np.linalg.norm(mapped, axis=1)) for v in vectors]
    assert max(cos) < 0.9                                          # no null key reproduces the mapping
    again = null_key_vectors(key, lambda r: shuffled_key(za, zb, r), donors, 3, np.random.default_rng(1), "cpu")
    assert np.array_equal(vectors, again)                          # seeded


def fake_b1(items, mapped_shift, null_shift, k=200, seed=0, key_sd=0.3):
    """B1.npz and B1_null.npz contents for 236 S items with donors: donor-signed shifts with item noise; every null key
    gets its own offset around null_shift (standard deviation key_sd)."""
    rng = np.random.default_rng(seed)
    donors = [it for it in items if it["set"] == "SD"]
    ids = np.array([dn["recipient"] for dn in donors])
    sign = np.array([dn["donor_sign"] for dn in donors])
    n = len(ids)
    arms = ["mapped", "random_key", "shuffled_key", "self_swap", "mapped_delta"]
    signed = np.column_stack([mapped_shift + rng.normal(size=n), null_shift + rng.normal(size=n),
                              null_shift + rng.normal(size=n), 2 + rng.normal(size=n), rng.normal(size=n)])
    b1 = {"effects": signed * sign[:, None], "arms": np.array(arms), "ids": ids, "donor_sign": sign}
    null_signed = null_shift + key_sd * rng.normal(size=(1, 2 * k)) + rng.normal(size=(n, 2 * k))
    null = {"effects": null_signed * sign[:, None], "ids": ids, "donor_sign": sign,
            "family": np.array(["random"] * k + ["shuffled"] * k)}
    return b1, null


def fake_rec(items):
    rows = [it for it in items if it["set"] == "S"]
    return {"S": {"ids": np.array([it["id"] for it in rows]), "log_h": np.array([it["log_h"] for it in rows])}}


def test_b1_key_null_passes_a_key_above_every_null(items):
    from plato.analyze import b1_key_null
    b1, null = fake_b1(items, mapped_shift=1.5, null_shift=0.0)
    res = b1_key_null(b1, null, fake_rec(items))
    assert res["n"] == 236 and res["passes"]
    assert res["random"]["p"] < 0.01 and res["shuffled"]["p"] < 0.01 and res["random"]["k"] == 200
    assert res["moves"]["horizons"] == 48 and res["moves"]["p"] < 0.01


def test_b1_key_null_fails_a_key_like_the_nulls(items):
    from plato.analyze import b1_key_null
    b1, null = fake_b1(items, mapped_shift=0.0, null_shift=0.0)
    res = b1_key_null(b1, null, fake_rec(items))
    assert not res["passes"] and res["random"]["p"] > 0.05


def test_b1_key_null_separates_rank_from_moving_the_answer(items):
    """Run 4's granite text case: every null key pushes away from the donor (-0.65), the mapped key does not move."""
    from plato.analyze import b1_key_null
    b1, null = fake_b1(items, mapped_shift=0.0, null_shift=-0.65, key_sd=0.1)
    res = b1_key_null(b1, null, fake_rec(items))
    assert res["passes"] and res["moves"]["p"] > 0.01


def test_b1_key_null_on_a_tiny_model(tiny, items, tmp_path):
    import argparse
    from plato.rotation import fit_key, shuffled_key
    from plato.steer import b1_key_null
    tok, model = tiny
    rng = np.random.default_rng(0)
    donors = [it for it in items if it["set"] == "SD"][:3]
    src = {"SD": {"ids": np.array([dn["id"] for dn in donors]), "states": rng.normal(size=(3, len(FRACS), 1, 32))}}
    za, zb = rng.normal(size=(200, 32)), rng.normal(size=(200, 64))
    key = fit_key(za, zb)
    args = argparse.Namespace(null_keys=2, deadline=float("inf"), device="cpu")
    b1_ids = [dn["recipient"] for dn in donors]
    b1_key_null(model, tok, src, key, lambda r: shuffled_key(za, zb, r), 0, 3, b1_ids, True, args, tmp_path)
    z = np.load(tmp_path / "B1_null.npz")
    assert z["effects"].shape == (3, 4) and list(z["ids"]) == b1_ids
    assert list(z["family"]) == ["random", "random", "shuffled", "shuffled"]
    assert list(z["donor_sign"]) == [dn["donor_sign"] for dn in donors]
    assert np.abs(z["effects"]).max() > 1e-4


def run_driver5(tmp_path, out):
    import os
    import subprocess
    import time
    from pathlib import Path
    driver = Path(__file__).resolve().parents[1] / "plato" / "box_driver5.sh"
    env = {**os.environ, "DRY_RUN": "1", "PLATO_OUT": str(out), "PLATO_MODELS": str(tmp_path / "models"),
           "PLATO_PYTHON": "python", "HF_HOME": str(tmp_path / "hf")}
    return subprocess.run(["bash", str(driver), str(int(time.time()) + 5 * 3600)], env=env, capture_output=True,
                          text=True, timeout=120)


def test_box_driver5_dry_run_units_and_resume(tmp_path):
    out = tmp_path / "plato6"
    first = run_driver5(tmp_path, out)
    assert first.returncode == 0, first.stdout + first.stderr
    dry = [line for line in first.stdout.splitlines() if line.startswith("DRY: ")]
    extracts = [line.split("--model ")[1].split()[0].split("/")[-1] for line in dry if "-m plato.extract" in line]
    assert extracts == ["Qwen3-8B", "gemma-4-31B-it", "gemma-2-9b-it", "phi-4", "Mistral-7B-Instruct-v0.3",
                        "granite-3.3-8b-instruct", "Qwen3-14B"]
    steers = [line for line in dry if "-m plato.steer" in line]
    units = [(line.split("--recipient ")[1].split()[0].split("/")[-1], line.split("--key ")[1].split()[0])
             for line in steers]
    assert units == [("gemma-4-31B-it", "chat"), ("gemma-2-9b-it", "text"), ("gemma-2-9b-it", "chat"),
                     ("phi-4", "text"), ("phi-4", "chat"), ("Mistral-7B-Instruct-v0.3", "text"),
                     ("granite-3.3-8b-instruct", "text"), ("granite-3.3-8b-instruct", "chat"),
                     ("Qwen3-14B", "text"), ("Qwen3-14B", "chat")]
    assert all("--b1-only --null-keys 200" in line for line in steers)
    assert dry[-1].startswith(f"DRY: timeout 1800 python -m plato.analyze {out} --skip-a3")
    assert not list((tmp_path / "models").iterdir())
    again = run_driver5(tmp_path, out)
    assert again.returncode == 0
    assert [line for line in again.stdout.splitlines() if line.startswith("DRY: ")] == [dry[-1]]


@pytest.mark.parametrize("earlier", ["plato4", "plato5"])
def test_box_driver5_refuses_earlier_results(tmp_path, earlier):
    assert run_driver5(tmp_path, tmp_path / earlier).returncode == 2
