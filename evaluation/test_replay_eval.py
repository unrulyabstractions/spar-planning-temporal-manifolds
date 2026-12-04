"""Tests for the runner's own logic (no GPU): label location, the other label's token, strata shuffles, and the
meaning/letter and odd/even arithmetic of analyze.py. Run (from evaluation/): python -m pytest -q test_replay_eval.py"""

import numpy as np
import pytest

import analyze
import replay_eval as re_


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3-1.7B tokenizer not cached")


@pytest.mark.parametrize("answer,char", [("I choose: b). My reasoning: x", "b"), ("I choose: **a) 5,000 dollars**.", "a"),
                                         ("I choose: 2). My reasoning", "2"), ("I choose: 1) My reasoning", "1")])
def test_locate_label_and_pair(tok, answer, char):
    end = tok.convert_tokens_to_ids("</think>")
    ids = tok.encode("some thinking, I choose: a) maybe", add_special_tokens=False) + [end] + \
        tok.encode("\n\n" + answer, add_special_tokens=False)
    idx, got = re_.locate_label(tok, ids, end, thinking=True)
    assert got == char and char in tok.decode([ids[idx]])          # the label token, after the marker only
    other = {"a": "b", "b": "a", "1": "2", "2": "1"}[char]
    oid = re_.label_pair(tok, ids[idx], char, other)
    assert tok.decode([oid]).replace(other, char) == tok.decode([ids[idx]])


def test_locate_label_needs_closed_thinking(tok):
    ids = tok.encode("I choose: a) but still thinking", add_special_tokens=False)
    assert re_.locate_label(tok, ids, tok.convert_tokens_to_ids("</think>"), thinking=True)[0] is None


def test_shuffle_within_strata():
    bank = {f"x{i}": {"near_first": i % 2 == 0, "regime": ["none", "both"][i % 4 // 2],
                      "horizon_grid_value": f"{i} days"} for i in range(40)}
    rows = [{"uid": u} for u in bank]
    hz = re_.shuffled_horizons(rows, bank, seed=3)
    assert sorted(hz.values()) == sorted(b["horizon_grid_value"] for b in bank.values())
    for u, v in hz.items():
        src = f"x{int(v.split()[0])}"
        assert (bank[src]["near_first"], bank[src]["regime"]) == (bank[u]["near_first"], bank[u]["regime"])
    assert hz != {u: b["horizon_grid_value"] for u, b in bank.items()}


def _items(n_pairs=30):
    r = np.logspace(np.log10(1 / 2.8), np.log10(2.8), n_pairs)
    return [{"pair_id": i, "near_first": nf, "h_over_far_delay": float(r[i])} for i in range(n_pairs) for nf in (False, True)]


def test_meaning_letter_split():
    items = _items()
    y0 = np.array([4 * np.log10(it["h_over_far_delay"]) for it in items])
    farfirst = np.array([not it["near_first"] for it in items])
    # a pure letter push: +1 toward the first label = +1 toward far when far is first, -1 when near is first
    letter = np.where(farfirst, 1.0, -1.0)
    st = analyze.arm_stats(items, y0, {"y_plus": y0 + letter, "y_minus": y0 - letter}, 0.1)
    assert abs(st["meaning"]) < 1e-9 and abs(st["letter"] - 1) < 1e-9
    # a pure meaning push with some disruption (even part)
    st = analyze.arm_stats(items, y0, {"y_plus": y0 + 2 - 0.5, "y_minus": y0 - 2 - 0.5}, 0.1)
    assert abs(st["meaning"] - 2) < 1e-9 and abs(st["letter"]) < 1e-9 and abs(st["even_mean"] + 0.5) < 1e-9


def test_switch_point_shift_in_decades():
    items = _items(60)
    logr = np.log10([it["h_over_far_delay"] for it in items])
    s = 8.0
    mk = lambda loc: s * (logr - loc)
    st = analyze.arm_stats(items, mk(0.0), {"y_plus": mk(-0.1), "y_minus": mk(0.1)}, 0.1)
    assert abs(st["delta_log10_H"] - 0.1) < 1e-3      # +x acts as a 10^0.1 longer horizon


def test_check_loops_detects_repeats_only():
    import check_loops
    block = list(range(64))
    assert check_loops.is_looping(list(range(5000, 5500)) + block * 4)       # stuck: one block over and over
    assert not check_loops.is_looping(list(range(2000)))                     # progressing: nothing repeats
    assert not check_loops.is_looping(block * 2)                             # too short to call


def test_batched_replay_matches_each_row_alone():
    """Right-padded batches read every row as a batch-1 pass would, with and without a steering edit (tiny random
    Qwen3 on CPU in float32, so any gap is padding leaking in, not bf16 arithmetic)."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering"))
    from steer.edits import LinearEdit

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    rep = object.__new__(re_.Replayer)
    from steer.hooks import steering
    rep.M, rep.layer, rep.batch_size, rep.steering = SimpleNamespace(model=model), 1, 3, steering
    lengths = [5, 9, 7, 12, 6]                                       # unequal, and 5 rows over batches of 3
    rep._cache = {f"u{i}": (list(range(1, n)), [n % 60 + 2]) for i, n in enumerate(lengths)}
    items = [{"uid": f"u{i}", "far_id": 3, "near_id": 4} for i in range(len(lengths))]
    edit = LinearEdit(np.eye(32)[0], typical_norm=5.0)
    for x in (0.0, 0.7):
        y, mass = rep.run(items, edit, x)
        for n, it in enumerate(items):
            y1, m1 = rep.run([it], edit, x)
            assert y[n] == pytest.approx(y1[0], abs=1e-5) and mass[n] == pytest.approx(m1[0], abs=1e-6)
    assert not np.allclose(rep.run(items, edit, 0.7)[0], rep.run(items, edit, 0.0)[0])   # the edit does act


def test_batched_replay_refuses_split_positions():
    rep = object.__new__(re_.Replayer)
    with pytest.raises(ValueError, match="positions='all' only"):
        rep.run([], None, 0.1, positions="generated")


def test_weights_in_float32_restores_the_exact_bf16_weights():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = transformers.Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with re_.weights_in(model, "float32"):
        assert model.dtype == torch.float32
    assert model.dtype == torch.bfloat16
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_health_uses_the_even_part_of_the_label_mass():
    # one-sided: +x lowers the mass as much as -x raises it (steering), so the even part is unchanged -> healthy
    even, ok = re_.label_mass_health(0.845, 1.000, 0.923, 0.95)
    assert abs(even - 0.9225) < 1e-12 and ok
    # both signs lose mass (disruption) -> unhealthy
    even, ok = re_.label_mass_health(0.85, 0.85, 0.923, 0.95)
    assert abs(even - 0.85) < 1e-12 and not ok


def test_gen_decodings_follow_the_baseline_run():
    pytest.importorskip("pbank.local_model")
    one = re_.gen_decodings("greedy", 5)                                   # greedy: one pass whatever is asked
    assert len(one) == 1 and one[0].mode == "greedy"
    assert re_.gen_decodings(None, 3)[0].mode == "greedy"                  # runs from before PR 19 record nothing
    run = {"mode": "sample", "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 7, "source": {}}
    ds = re_.gen_decodings(run, 3)
    assert [d.mode for d in ds] == ["sample"] * 3 and [d.seed for d in ds] == [7, 8, 9]
    assert all((d.temperature, d.top_p, d.top_k) == (1.0, 0.95, 64) for d in ds)
    with pytest.raises(ValueError):
        re_.gen_decodings({"mode": "beam"}, 1)


def test_run_settings_reads_decoding(tmp_path):
    import json
    base = {"model": "m", "thinking": True, "max_new_tokens": 4096, "batch_size": 8}
    (tmp_path / "run.json").write_text(json.dumps({"settings": base}))
    assert re_.run_settings(tmp_path)["decoding"] == "greedy"
    dec = {"mode": "sample", "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 0}
    (tmp_path / "run.json").write_text(json.dumps({"settings": base | {"decoding": dec}}))
    assert re_.run_settings(tmp_path)["decoding"] == dec


def test_match_strength_finds_the_matching_scale():
    f = lambda x: 0.3 * x ** 2                                             # damage grows with strength
    x, fx, ok, steps = re_.match_strength(f, target=1.2, x0=0.01)
    assert ok and abs(fx / 1.2 - 1) <= re_.N6_TOLERANCE and abs(x - 2.0) < 0.15 and steps < 30
    x, fx, ok, _ = re_.match_strength(f, target=1e-6, x0=5.0)             # from above, by halving
    assert ok and abs(fx / 1e-6 - 1) <= re_.N6_TOLERANCE
    assert not re_.match_strength(lambda x: 0.0, target=1.0, x0=1.0)[2]   # no damage at any strength: not matched


def test_method_dirs_site_filter_and_duplicates(tmp_path):
    import json
    for name, site in (("caa", "label"), ("caa", "prelabel"), ("reward", "label")):
        d = tmp_path / f"{name}__{site}"
        d.mkdir()
        (d / "method.json").write_text(json.dumps({"method": name, "site": site}))
    assert set(re_.method_dirs(tmp_path, "label")) == {"caa", "reward"}
    assert re_.method_dirs(tmp_path, "prelabel")["caa"].name == "caa__prelabel"
    with pytest.raises(SystemExit):
        re_.method_dirs(tmp_path)                                          # caa twice, no site given


def sweep_rows(odds, healthy=None, se=0.01):
    xs = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
    healthy = healthy or [True] * len(odds)
    return [{"x": x, "mean_odd_logit": o, "mean_odd_se": se, "healthy": h} for x, o, h in zip(xs, odds, healthy)]


def test_choose_strength_target_rule_is_unchanged():
    from replay_eval import choose_strength
    assert choose_strength(sweep_rows([0.1, 0.5, 1.2, 2.0, 3.0, 4.0]), "target", 1.0) == (
        0.1, "smallest healthy x with |mean odd| >= target")
    # Qwen3-8B 2026-11-25: the reversed effect at x = 0.8 (|-1.16| >= 1) counts as reaching the target.
    qwen = sweep_rows([0.084, 0.183, 0.403, 0.652, 0.582, -1.160])
    assert choose_strength(qwen, "target", 1.0) == (0.8, "smallest healthy x with |mean odd| >= target")
    assert choose_strength(sweep_rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), "target", 1.0) == (
        0.8, "target not reached while healthy: largest healthy x")
    assert choose_strength(sweep_rows([0.1] * 6, [False] * 6), "target", 1.0)[0] == 0.02


def test_choose_strength_peak_rule_stops_at_the_first_sign_change():
    from replay_eval import choose_strength
    qwen = sweep_rows([0.084, 0.183, 0.403, 0.652, 0.582, -1.160])
    assert choose_strength(qwen, "peak", 1.0) == (
        0.2, "peak: largest |mean odd| among healthy x before the effect changes sign")
    # A method that steers backwards from the start is kept (sign is a result); unhealthy x are never chosen.
    assert choose_strength(sweep_rows([-0.1, -0.3, -0.6, -0.4, -2.0, 0.1], [True] * 4 + [False, True]), "peak", 1.0)[0] == 0.1
    assert choose_strength(sweep_rows([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), "peak", 1.0)[0] == 0.8


def test_choose_strength_peak_rule_ignores_signs_within_noise():
    from replay_eval import choose_strength
    peak = "peak: largest |mean odd| among healthy x before the effect changes sign"
    # x = 0.02 is noise of the other sign (|-0.01| < 2 x 0.02): it sets neither the sign nor a change. The old rule
    # took its sign and stopped at x = 0.05, choosing 0.02.
    assert choose_strength(sweep_rows([-0.01, 0.1, 0.3, 0.5, 0.4, -0.8], se=0.02), "peak", 1.0) == (0.2, peak)
    # a dip into noise mid-sweep (-0.02 at x = 0.1) is not a sign change either; noise rows are never chosen
    assert choose_strength(sweep_rows([0.1, 0.2, -0.02, 0.6, 0.9, -1.2], se=0.02), "peak", 1.0) == (0.4, peak)
    # a clear reversal still stops the sweep, with the method's sign from its first clear row
    assert choose_strength(sweep_rows([0.01, -0.2, -0.5, 0.4, -0.9, -1.0], se=0.02), "peak", 1.0) == (0.1, peak)
    # nothing clear of noise: the largest |mean odd|, said so
    assert choose_strength(sweep_rows([0.01, -0.03, 0.02, 0.0, 0.01, -0.02], se=0.02), "peak", 1.0) == (
        0.05, "peak: no healthy x clear of noise; largest |mean odd|")


def test_order_balanced_se_matches_a_simulation():
    from replay_eval import order_balanced_mean, order_balanced_se
    rng = np.random.default_rng(0)
    items = [{"near_first": k % 3 == 0} for k in range(60)]          # unequal groups: 20 near-first, 40 far-first
    scale = np.array([0.5 if it["near_first"] else 2.0 for it in items])
    means = [order_balanced_mean(rng.normal(size=60) * scale, items) for _ in range(4000)]
    ses = [order_balanced_se(rng.normal(size=60) * scale, items) for _ in range(400)]
    assert np.mean(ses) == pytest.approx(np.std(means), rel=0.05)
    one_order = [{"near_first": True}] * 4
    assert order_balanced_se(np.array([1.0, 2.0, 3.0, 4.0]), one_order) == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2)


def test_prompt_write_span_edits_each_rows_prompt_tokens_only():
    """Write span "prompt" in a batched replay: per row, every prompt state is edited and no reply or padding state
    is, with rows of different prompt lengths in one pass; each row reads as hooks.replay_logits(positions="prompt")
    alone. Span "all" is what the replay did before the span existed: one steering block over every pass."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering"))
    from steer.edits import LinearEdit
    from steer.hooks import replay_logits, steering
    from steer.layers import decoder_layers

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    rep = object.__new__(re_.Replayer)
    rep.M, rep.layer, rep.batch_size, rep.steering = SimpleNamespace(model=model), 1, 2, steering
    # (prompt, reply) lengths; by total length the rows run 2, 0, 1, which is not their prompt-length order
    shapes = [(6, 2), (3, 7), (4, 1)]
    rep._cache = {f"u{i}": (list(range(1, 1 + p)), list(range(20, 20 + a))) for i, (p, a) in enumerate(shapes)}
    items = [{"uid": f"u{i}", "far_id": 3, "near_id": 4} for i in range(len(shapes))]
    edit = LinearEdit(np.eye(32)[0], typical_norm=5.0)
    order = sorted(range(len(shapes)), key=lambda i: sum(shapes[i]))
    passes = [order[s: s + rep.batch_size] for s in range(0, len(order), rep.batch_size)]

    def states_after_block_1(x):
        """Per pass, the residual stream entering block 2 (block 1's output, after the edit)."""
        seen = []
        handle = decoder_layers(model)[1].register_forward_pre_hook(
            lambda m, args, kwargs: seen.append((args[0] if args else kwargs["hidden_states"]).clone()),
            with_kwargs=True)
        try:
            y, _ = rep.run(items, edit, x)
        finally:
            handle.remove()
        return seen, y

    # the horizon spans need a bank and a tokenizer: test_patching.py
    for span in ("all", "prompt"):
        rep.write_span = span
        unedited, _ = states_after_block_1(0.0)
        edited, y = states_after_block_1(0.7)
        assert len(edited) == len(passes)
        for rows, h0, h1 in zip(passes, unedited, edited):
            changed = (h1 - h0).abs().amax(-1) > 0                          # [rows, tokens]
            for r, i in enumerate(rows):
                p, a = shapes[i]
                want = torch.zeros(changed.shape[1], dtype=torch.bool)
                want[: p if span == "prompt" else p + a] = True              # never the padding after p + a
                assert torch.equal(changed[r], want), (span, i)
        if span == "prompt":
            for n, it in enumerate(items):
                p_ids, a_ids = rep._cache[it["uid"]]
                lg = replay_logits(model, p_ids, a_ids, edit, 0.7, 1, positions="prompt")
                assert y[n] == pytest.approx(float(lg[3] - lg[4]), abs=1e-5)
        else:
            with torch.no_grad(), steering(model, edit, 0.7, 1, "all"):
                lg = rep._last_logits([p + a for p, a in map(rep.seqs, items)])
            assert np.array_equal(y, re_.Replayer._readout(items, lg)[0])


def write_bundle(d, method, kind, arrays, layer=3, site="prompt_end", typical_norm=2.0, fit_uids=()):
    """A bundle that steer.methods.load accepts (format and file hashes), with the fields the runner reads; fit_uids:
    the prompts it says it was fitted on."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering"))
    from steer.activations import file_sha256
    d.mkdir(parents=True)
    np.savez(d / "arrays.npz", **arrays)
    (d / "fit.json").write_text(json.dumps({"diagnostics": {"typical_norm": typical_norm}}))
    (d / "fit_uids.jsonl").write_text("".join(json.dumps({"uid": u}) + "\n" for u in fit_uids))
    (d / "search.jsonl").write_text("")
    request = {"typical_norm": typical_norm} if kind == "push" else {"name": "shift"}
    meta = {"format": "steer-method/1", "method_id": d.name, "method": method, "kind": kind, "layer": layer,
            "site": site, "default_positions": "all", "request": request,
            "files": {n: file_sha256(d / n) for n in ("arrays.npz", "fit.json", "fit_uids.jsonl", "search.jsonl")}}
    (d / "method.json").write_text(json.dumps(meta))
    return d


class AddReplayer:
    """y = 1 + x × (an effect per edit object), label mass 0.9; plain() reads the unsteered y."""

    batch_size = 4

    def __init__(self):
        self.calls = []

    def run(self, items, edit, x, positions="all"):
        self.calls.append((edit, x))
        return np.full(len(items), 1.0 + x * 0.5, np.float32), np.full(len(items), 0.9, np.float32)

    def plain(self, it):
        torch = pytest.importorskip("torch")
        lg = torch.zeros(8)
        lg[it["far_id"]] = 1.0
        return lg


@pytest.mark.parametrize("only", ["trend", "curve-displace"])
def test_methods_dir_with_only_a_non_caa_bundle_replays_from_a_fixed_calibration(tmp_path, only):
    """The confirm stage: a methods directory with the screen's winner alone and screen.py's calibration.json."""
    import json
    from types import SimpleNamespace
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prompt_bank"))   # pbank, when not installed
    d = 6
    methods = tmp_path / "methods"
    if only == "trend":
        write_bundle(methods / "trend__L3_prompt_end", "trend", "push", {"direction": np.eye(d)[0], "typical_norm": 2.0})
    else:
        t = np.linspace(0, 3, 5)
        write_bundle(methods / "curve-displace__L3_prompt_end", "curve-displace", "target",
                     {"mu": np.zeros(d), "U": np.eye(d)[:, :2], "t_grid": t, "curve": np.stack([t, t ** 2], 1),
                      "t_means": t, "z_means": np.stack([t, t ** 2], 1), "counts": np.ones(5), "bandwidth": 0.5,
                      "explained": np.array([0.9, 0.1])})
    draws = tmp_path / "draws"
    draws.mkdir()
    rng = np.random.default_rng(0)
    np.savez(draws / "draws.npz", **{f: rng.normal(size=(3, d)) for f in ("isotropic", "covariance", "real_diff")})
    bank = tmp_path / "bank"
    bank.mkdir()
    (bank / "prompts.jsonl").write_text("")
    out = tmp_path / "out"
    out.mkdir()
    re_.write_jsonl_atomic(out / "items.jsonl", [{"uid": f"v{i}", "split": "verification", "far_id": 1, "near_id": 2,
                                                  "chosen": "far"} for i in range(3)])
    cal = {"x_push": 0.4 if only == "trend" else None, "x_shift": 1.0 if only == "trend" else 2.0, "fold": None,
           "rule": "fixed by screen.py select", "write_span": "prompt"}
    (out / "calibration.json").write_text(json.dumps(cal))
    args = SimpleNamespace(bank=str(bank), activations="unused", methods=str(methods), draws=str(draws), k=2,
                           n0_check=2, out=str(out), write_span="prompt", site=None,
                           arms=[only, "covariance"] if only == "trend" else [only])

    assert re_.stage_calibrate(args, None, None, None) == cal       # returns before looking for a caa bundle
    assert re_.methods_layer(re_.method_dirs(methods)) == 3
    arms = {a["arm"]: a for a in re_.build_arms(args, cal)}
    assert arms[only]["family"] == "method" and arms[only]["kind"] == ("push" if only == "trend" else "target")
    rep = AddReplayer()
    re_.stage_replay(args, None, None, rep, cal, keep_arm=lambda a: re_.arm_selected(a, args.arms))
    x = cal["x_push"] if only == "trend" else cal["x_shift"]
    replayed = {xx for _, xx in rep.calls}
    assert {x, -x} <= replayed
    if only == "trend":                                               # the push nulls at the winner's strength
        assert {"covariance[0]", "covariance[1]"} <= set(arms)
        assert sum(1 for _, xx in rep.calls if xx == 0.4) == 1 + 2   # trend and two covariance draws
    with pytest.raises(SystemExit, match="write span"):
        re_.stage_calibrate(SimpleNamespace(**{**vars(args), "write_span": "all"}), None, None, None)


def test_trend_and_probe_are_ranked_methods():
    from types import SimpleNamespace
    import json
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("caa", "trend", "probe", "reward"):
            (Path(tmp) / name).mkdir()
            (Path(tmp) / name / "method.json").write_text(json.dumps({"method": name, "site": "label"}))
        args = SimpleNamespace(methods=tmp, k=1, out=tmp)
        arms = {a["arm"]: a for a in re_.build_arms(args, {"x_push": 0.2, "x_shift": 1.0})}
    assert all(arms[m]["family"] == "method" and arms[m]["kind"] == "push" and arms[m]["x"] == 0.2
               for m in ("caa", "trend", "probe"))
    assert arms["reward"]["family"] == "control"
    assert re_.arm_selected(arms["trend"], ["trend", "covariance"]) and re_.arm_selected(arms["covariance[0]"], ["trend", "covariance"])


def test_prediction_interval_p_by_hand():
    import nulls
    # K = 3 nulls: mean 0.2, sd 0.1 (ddof 1), scale 0.1 sqrt(4/3); t with 2 df, P(T > z) = (1 - z / sqrt(2 + z^2)) / 2.
    # P(|N| >= 0.5) = P(N >= 0.5) + P(N <= -0.5): z = 0.3 / scale = 2.598076 -> 0.060845 (the old one-sided p), and
    # z = 0.7 / scale = 6.062178 -> (1 - 6.062178 / 6.225049) / 2 = 0.013074
    null = np.array([0.1, 0.2, 0.3])
    assert nulls.prediction_interval_p(0.5, null) == pytest.approx(0.060845 + 0.013074, abs=1e-6)
    assert nulls.rank_p(0.5, null) == pytest.approx(0.25)            # rank p cannot go below 1 / (K + 1)
    assert nulls.prediction_interval_p(0.2, null) == pytest.approx(0.5 + 0.037090, abs=1e-6)
    assert nulls.prediction_interval_p(-0.5, null) == 1.0 == nulls.rank_p(-0.5, null)   # stat <= 0: p = 1 in both
    assert np.isnan(nulls.prediction_interval_p(0.5, np.array([0.1])))
    assert np.isnan(nulls.prediction_interval_p(0.5, np.array([0.1]), symmetric=True))


def test_prediction_interval_p_symmetric_on_the_11_29_numbers():
    """2026-11-29 report, CAA@horizon +2.73 vs covariance nulls -1.96, -0.18, -2.75: rank p 0.50 (one null is bigger in
    size), but the signed one-sided PI p was 0.051. Random directions' sign is arbitrary, so the symmetric PI p takes
    the nulls as centred at 0: s^2 = mean(null^2) = 3.812168, z = 2.73 / s = 1.398224, two-sided with t on 3 df
    (F(t) = 1/2 + (atan(t/sqrt3) + (t/sqrt3) / (1 + t^2/3)) / pi): 0.256485."""
    import nulls
    from scipy import stats
    stat, null = 2.73, np.array([-1.96, -0.18, -2.75])
    assert nulls.rank_p(stat, null) == pytest.approx(0.5)
    assert nulls.prediction_interval_p(stat, null, symmetric=True) == pytest.approx(0.256485, abs=1e-6)
    # the review's check: the null set symmetrised by hand (each draw and its negative) in the old one-sided formula
    # gives 0.145; the old formula on the signed draws gave the 0.051 the report printed
    sym = np.r_[null, -null]
    one_sided = lambda s, n: stats.t.sf((s - n.mean()) / (n.std(ddof=1) * np.sqrt(1 + 1 / len(n))), len(n) - 1)
    assert one_sided(stat, sym) == pytest.approx(0.145, abs=1e-3) and one_sided(stat, null) == pytest.approx(0.0515, abs=1e-3)
    # two-sided, like rank p's |null|: a large negative stat is not evidence (p = 1), and a +stat and a -stat null agree
    assert nulls.prediction_interval_p(-stat, null, symmetric=True) == 1.0
    assert nulls.prediction_interval_p(stat, -null, symmetric=True) == nulls.prediction_interval_p(stat, null, symmetric=True)


def test_prediction_interval_p_sits_beside_rank_p():
    """compare_to_nulls passes PI p the sidedness rank p has: |null| always, and centred at 0 for the sign-free random
    directions (SIGN_FREE, n6), a fitted mean for nulls whose sign is not arbitrary (patch-null, sf-null, shuffled)."""
    import nulls

    def arm(name, family, meaning, kind="push", k=None):
        return {"arm": name, "family": family, "kind": kind, "k": k, "x": 1.0, "meaning": meaning, "delta_log10_H": meaning}
    draws = [-1.96, -0.18, -2.75]
    res = {a["arm"]: a for a in [arm("caa", "method", 2.73), arm("patch:dpc4", "patch", 2.73, "patch", 4),
                                 *(arm(f"{fam}[{i}]", fam, m) for fam in ("covariance", "isotropic", "real_diff",
                                                                          "n6:caa", "shuffled:caa")
                                   for i, m in enumerate(draws)),
                                 *(arm(f"patch-null:k4[{i}]", "patch-null:k4", m, "patch", 4) for i, m in enumerate(draws))]}
    comps = analyze.compare_to_nulls(res)
    for fam in ("covariance", "isotropic", "real_diff", "n6:caa"):
        cell = comps["caa"][fam]["meaning"]
        assert cell["K"] == 3 and cell["p"] == 0.5
        assert cell["p_pi"] == pytest.approx(nulls.prediction_interval_p(2.73, np.array(draws), symmetric=True))
    for name, fam in (("caa", "shuffled:caa"), ("patch:dpc4", "patch-null:k4")):
        cell = comps[name][fam]["meaning"]
        assert cell["p"] == 0.5 and cell["p_pi"] == pytest.approx(nulls.prediction_interval_p(2.73, np.array(draws)))


def test_gencheck_results_rank_sf_against_its_own_nulls_only(tmp_path):
    """The families a precision-card run writes (2026-12-02 review, finding 1): sf and sentence arms were pooled as
    null families for caa, and sf was never ranked against its sf-null draws. Now sf is ranked against the sf-null
    family of its own mode, k and rungs only (with a bootstrap CI), sentence arms are reported but not ranked, and the
    push arm sees only its push nulls."""
    items = [{"uid": f"u{i}", "pair_id": i // 2, "near_first": bool(i % 2), "h_over_far_delay": 1.0 + i,
              "split": "verification"} for i in range(4)]

    def write(name, odd, family, kind, k=None, x=1.0, ys=None):
        for sign in ("+", "-"):
            y = ys if ys is not None else [odd + 0.1 * i for i in range(4)]
            rows = [{"uid": f"u{i}", "y": v if sign == "+" else -v, "family": family, "kind": kind, "k": k,
                     "span": "horizon", "x": x if sign == "+" else -x} for i, v in enumerate(y)]
            re_.write_jsonl_atomic(tmp_path / "gencheck" / f"{name}{sign}.jsonl", rows)

    (tmp_path / "gencheck").mkdir()
    re_.write_jsonl_atomic(tmp_path / "gencheck" / "none.jsonl", [{"uid": f"u{i}", "y": 0.0, "span": "horizon"}
                                                                  for i in range(4)])
    write("caa@horizon", 2.0, "method", "push")
    for i, m in enumerate([0.3, -0.5, 0.2]):
        write(f"covariance[{i}]@horizon", m, "covariance", "push")
    write("sf:shift:dpc4@horizon", 1.5, "sf", "patch", k=4)
    write("sf:shift:dpc4@horizon=2", 3.0, "sf", "patch", k=4, x=2.0)
    write("sf:set:dpc4@horizon", 1.0, "sf", "patch", k=4)
    for i, m in enumerate([-0.69, 0.65, 0.1, -0.2, 0.3, 0.0]):
        write(f"sf-null:shift:k4[{i}]@horizon", m, "sf-null:shift:k4", "patch", k=4)
    for i, m in enumerate([0.4, -0.1]):
        write(f"sf-null:set:k4[{i}]@horizon", m, "sf-null:set:k4", "patch", k=4)
    write("sf-null:shift:k8[0]@horizon", 9.0, "sf-null:shift:k8", "patch", k=8)
    write("prompt:shift@horizon", 1.2, "sentence", "prompt")
    write("prompt:set@horizon", 0.9, "sentence", "prompt")
    got = analyze.gencheck_results(tmp_path, items, boot=50)
    comps = got["comparisons"]
    assert set(comps["caa@horizon"]) == {"covariance"} and comps["caa@horizon"]["covariance"]["meaning"]["K"] == 3
    assert set(comps["sf:shift:dpc4@horizon"]) == {"sf-null:shift:k4"}
    cell = comps["sf:shift:dpc4@horizon"]["sf-null:shift:k4"]["meaning"]
    assert cell["K"] == 6 and cell["p"] == pytest.approx(1 / 7) and cell["stat"] == pytest.approx(1.5 + 0.15)
    assert set(comps["sf:set:dpc4@horizon"]) == {"sf-null:set:k4"} and \
        comps["sf:set:dpc4@horizon"]["sf-null:set:k4"]["meaning"]["K"] == 2
    assert comps["sf:shift:dpc4@horizon=2"] == {}          # no nulls were run at 2 rungs: no comparison, not the 1-rung ones
    assert not any(n.startswith(("prompt:", "sf-null:", "covariance")) for n in comps)   # reported, or nulls: not ranked
    arms = got["arms"]
    assert arms["sf:shift:dpc4@horizon"]["ci"]["meaning"] is not None and arms["prompt:shift@horizon"]["ci"]
    assert "ci" not in arms["sf-null:shift:k4[0]@horizon"] and "ci" not in arms["covariance[0]@horizon"]


def test_gen_arm_entries():
    md = {"caa": "/m/caa", "curve-displace": "/m/curve"}
    cal = {"x_push": 0.4, "x_shift": 1.0}
    parse = lambda e: re_.parse_gen_arm(e, md, cal, "from_horizon")
    assert parse("caa") == ("caa", {"family": "method", "src": "/m/caa"}, "push", 0.4, "from_horizon")
    assert parse("caa@horizon=1.6")[0::3] == ("caa@horizon", 1.6) and parse("caa@horizon=1.6")[4] == "horizon"
    assert parse("covariance[2]@horizon")[1] == {"family": "covariance", "row": 2}
    assert parse("curve-displace")[3] == 1.0 and parse("curve-displace")[2] == "target"
    assert parse("patch:full")[1] == {"family": "patch", "basis": "full"} and parse("patch:top-pc")[3] == 1.0
    assert parse("patch:curve-displace")[1] == {"family": "patch", "basis": "curve-displace", "src": "/m/curve"}
    assert parse("patch-null:k8[3]")[1] == {"family": "patch-null:k8", "k": 8, "row": 3}
    assert parse("patch:text")[2] == "text" and parse("nonsense") is None


def test_names_horizon_matches_whole_numbers_only():
    assert re_.names_horizon("over 7 years the", "7 years") and re_.names_horizon("in 0.7 years", "0.7 years")
    assert not re_.names_horizon("in 70 years", "7 years") and not re_.names_horizon("in 0.7 years", "7 years")
    assert not re_.names_horizon("in 11 years", "1 years") and not re_.names_horizon("in 1,7 years", "7 years")


def test_gencheck_results_rank_against_nulls_of_the_same_span(tmp_path):
    items = [{"uid": f"u{i}", "pair_id": i // 2, "near_first": bool(i % 2), "h_over_far_delay": 1.0 + i, "split": "verification"}
             for i in range(4)]

    def write(name, plus, minus, span, family, kind="push"):
        for sign, y in (("+", plus), ("-", minus)):
            rows = [{"uid": f"u{i}", "y": v, "family": family, "kind": kind, "k": None, "span": span, "x": 1.0 if sign == "+" else -1.0}
                    for i, v in enumerate(y)]
            re_.write_jsonl_atomic(tmp_path / "gencheck" / f"{name}{sign}.jsonl", rows)

    (tmp_path / "gencheck").mkdir()
    re_.write_jsonl_atomic(tmp_path / "gencheck" / "none.jsonl", [{"uid": f"u{i}", "y": 0.0, "span": "x"} for i in range(4)])
    write("caa", [1.0] * 4, [-1.0] * 4, "from_horizon", "method")
    for i, m in enumerate([0.1, 0.2, 0.3]):
        write(f"covariance[{i}]", [m] * 4, [-m] * 4, "from_horizon", "covariance")
    write("caa@horizon", [5.0] * 4, [-5.0] * 4, "horizon", "method")
    write("covariance[0]@horizon", [0.1] * 4, [-0.1] * 4, "horizon", "covariance")
    got = analyze.gencheck_results(tmp_path, items)
    assert got["arms"]["caa"]["meaning"] == pytest.approx(1.0) and got["arms"]["caa"]["n_items"] == 4
    assert got["comparisons"]["caa"]["covariance"]["meaning"]["K"] == 3        # its own span's nulls, not the horizon one
    horizon = got["comparisons"]["caa@horizon"]["covariance"]["meaning"]
    assert horizon["K"] == 1 and np.isnan(horizon["p_pi"])


def test_gencheck_results_rank_and_pair_the_reward_at_the_arm_strength(tmp_path):
    """PR 28 review: a push arm with an =x override (caa@horizon=1.6) was ranked against nulls run at the calibrated
    strength, and a family run at two strengths was pooled. Now only the draws at the arm's x count, and the reward
    control is paired at that x too."""
    items = [{"uid": f"u{i}", "pair_id": i // 2, "near_first": bool(i % 2), "h_over_far_delay": 1.0 + i}
             for i in range(4)]

    def write(name, effect, family, x, span):
        for sign, s in (("+", 1), ("-", -1)):
            rows = [{"uid": f"u{i}", "y": s * (effect + 0.1 * i), "family": family, "kind": "push", "k": None,
                     "span": span, "x": s * x} for i in range(4)]
            re_.write_jsonl_atomic(tmp_path / "gencheck" / f"{name}{sign}.jsonl", rows)

    (tmp_path / "gencheck").mkdir()
    re_.write_jsonl_atomic(tmp_path / "gencheck" / "none.jsonl", [{"uid": f"u{i}", "y": 0.0} for i in range(4)])
    write("caa@horizon", 2.0, "method", 1.6, "horizon")
    write("reward@horizon", 0.5, "control", 1.6, "horizon")
    for i, (m, x) in enumerate([(0.1, 0.4), (0.2, 0.4), (0.3, 0.4), (3.0, 1.6), (-0.4, 1.6)]):
        write(f"covariance[{i}]@horizon", m, "covariance", x, "horizon")     # one family, run at two strengths
    write("shuffled:caa[0]@horizon", 0.1, "shuffled:caa", 0.4, "horizon")   # at the calibrated strength only
    write("caa", 2.0, "method", 1.6, "from_horizon")
    write("reward", 0.5, "control", 0.4, "from_horizon")
    got = analyze.gencheck_results(tmp_path, items, boot=20)
    cov = got["comparisons"]["caa@horizon"]["covariance"]["meaning"]
    assert cov["K"] == 2 and cov["p"] == pytest.approx(2 / 3)           # the 3.0 draw at 1.6 beats it; 0.4 draws unseen
    assert "shuffled:caa" not in got["comparisons"]["caa@horizon"]
    assert got["arms"]["caa@horizon"]["vs_reward"]["diff"] == pytest.approx(1.5)
    assert "vs_reward" not in got["arms"]["caa"]                         # its reward ran at 0.4, not 1.6
    prim = analyze.primary_tests({}, {}, got)
    assert prim["caa@horizon"] == {"family": None, "readout": "generation", "reason": "not run: shuffled:caa at x = 1.6"}


def test_check_gen_strengths_refuses_two_strengths_under_one_name(tmp_path):
    arm = lambda name, x: (name, {"family": "method"}, "push", x, "horizon")
    re_.check_gen_strengths([arm("caa@horizon+", 0.4), arm("caa@horizon-", -0.4)], tmp_path)
    with pytest.raises(ValueError, match="at x = 0.4 and at x = 1.6"):     # caa@horizon and caa@horizon=1.6
        re_.check_gen_strengths([arm("caa@horizon+", 0.4), arm("caa@horizon+", 1.6)], tmp_path)
    re_.write_jsonl_atomic(tmp_path / "caa@horizon+.jsonl", [{"uid": "u0", "x": 0.4}])
    re_.check_gen_strengths([arm("caa@horizon+", 0.4)], tmp_path)          # a resume at the same strength
    with pytest.raises(ValueError, match="generated at x = 0.4, not 1.6"):  # a rerun at a new one
        re_.check_gen_strengths([arm("caa@horizon+", 1.6)], tmp_path)
    re_.write_jsonl_atomic(tmp_path / "none.jsonl", [{"uid": "u0"}])        # older rows without x: not checked
    re_.check_gen_strengths([arm("none", 0.0)], tmp_path)


def test_gencheck_results_natural_only_drops_items_forced_in_either_sign_or_the_noop(tmp_path):
    """u0 forced at +x, u3 in the noop: natural_only scores the arm on u1, u2 only, so a forced item's y (near 0 by
    construction here, as on the box) cannot make an odd part."""
    items = [{"uid": f"u{i}", "pair_id": i // 2, "near_first": bool(i % 2), "h_over_far_delay": 1.0 + i, "split": "verification"}
             for i in range(4)]
    (tmp_path / "gencheck").mkdir()
    re_.write_jsonl_atomic(tmp_path / "gencheck" / "none.jsonl",
                           [{"uid": f"u{i}", "y": -6.0, "forced": i == 3} for i in range(4)])
    for sign, ys in (("+", [0.0, -5.0, -5.0, -5.0]), ("-", [-7.0, -7.0, -7.0, -7.0])):
        rows = [{"uid": f"u{i}", "y": y, "forced": sign == "+" and i == 0, "family": "patch", "kind": "patch", "k": None,
                 "span": "from_horizon", "x": 1.0 if sign == "+" else -1.0} for i, y in enumerate(ys)]
        re_.write_jsonl_atomic(tmp_path / "gencheck" / f"patch:full{sign}.jsonl", rows)
    every = analyze.gencheck_results(tmp_path, items)["arms"]["patch:full"]
    natural = analyze.gencheck_results(tmp_path, items, natural_only=True)["arms"]["patch:full"]
    assert every["n_items"] == 4 and every["odd_mean"] == pytest.approx((3.5 + 1 + 1 + 1) / 4)
    assert natural["n_items"] == 2 and natural["odd_mean"] == pytest.approx(1.0)


def test_gencheck_results_natural_only_reports_an_arm_forced_on_every_item_as_empty(tmp_path):
    """2026-11-29 box th: a +x steer kept on through the reasoning force-closed all 48 traces, and the bootstrap
    crashed on the empty arm. It is reported with n_items 0 and no statistics, and the other arms still are."""
    items = [{"uid": f"u{i}", "pair_id": i // 2, "near_first": bool(i % 2), "h_over_far_delay": 1.0 + i, "split": "verification"}
             for i in range(4)]
    (tmp_path / "gencheck").mkdir()
    re_.write_jsonl_atomic(tmp_path / "gencheck" / "none.jsonl", [{"uid": f"u{i}", "y": -6.0, "forced": False} for i in range(4)])
    for name, forced_plus in (("caa", True), ("patch:full", False)):
        for sign in "+-":
            rows = [{"uid": f"u{i}", "y": 1.0 if sign == "+" else -1.0, "forced": sign == "+" and forced_plus,
                     "family": "method" if name == "caa" else "patch", "kind": "push", "k": None, "span": "from_horizon",
                     "x": 1.0 if sign == "+" else -1.0} for i in range(4)]
            re_.write_jsonl_atomic(tmp_path / "gencheck" / f"{name}{sign}.jsonl", rows)
    got = analyze.gencheck_results(tmp_path, items, boot=50, natural_only=True)["arms"]
    assert got["caa"]["n_items"] == 0 and "meaning" not in got["caa"] and "ci" not in got["caa"]
    assert got["patch:full"]["n_items"] == 4 and got["patch:full"]["meaning"] == pytest.approx(1.0)


def test_force_close_answers_only_traces_whose_thinking_never_closed():
    """A trace without the end-of-thinking token gets close + a greedy answer from prompt + trace + close; a closed
    trace is left as it is, and nothing is forced with thinking off."""
    END = 9
    close = [7, END, 8]

    class FakeModel:
        def __init__(self):
            self.prefixes = []

        def prompt_ids(self, text, thinking):
            return [100 + len(text)]

        def continue_greedy(self, prefixes, max_new_tokens):
            self.prefixes += prefixes
            return [[50 + n] for n in range(len(prefixes))]

    M = FakeModel()
    ids = [[1, 2, 3], [1, END, 4], [5]]
    forced = re_.force_close(M, ["ab", "abc", "abcd"], ids, END, close, thinking=True)
    assert forced == [True, False, True]
    assert M.prefixes == [[102, 1, 2, 3] + close, [104, 5] + close]
    assert ids == [[1, 2, 3] + close + [50], [1, END, 4], [5] + close + [51]]
    unchanged = [[1, 2, 3]]
    assert re_.force_close(M, ["ab"], unchanged, END, close, thinking=False) == [False] and unchanged == [[1, 2, 3]]


def test_continue_greedy_batch_matches_each_row_alone():
    """Left-padded continuation of unequal prefixes reads as batch-1 runs (tiny random Qwen3, float32 on CPU)."""
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    M = object.__new__(re_.Model)
    M.model, M.tok = model, SimpleNamespace(pad_token_id=0)
    M.lcm = SimpleNamespace(input_device=torch.device("cpu"), end_ids=[63])
    prefixes = [list(range(1, 6)), list(range(10, 22)), list(range(30, 38))]
    batch = M.continue_greedy(prefixes, max_new_tokens=6)
    assert batch == [M.continue_greedy([p], max_new_tokens=6)[0] for p in prefixes]
    assert all(63 not in row for row in batch)


def test_default_write_span_keeps_edits_out_of_the_reasoning_when_thinking_is_on():
    assert re_.default_write_span(thinking=True) == "prompt"
    assert re_.default_write_span(thinking=False) == "all"
