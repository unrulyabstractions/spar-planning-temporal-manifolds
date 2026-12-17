"""The bridge (BridgeSpec.md, plato/bridge.py) on CPU: the key and its nulls, Alan's centroid stage run end to end
on tiny random models of the real architectures (Qwen3, Gemma 4) behind their real tokenizers, the scoring on planted
readouts, and the box driver's dry run."""

import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from plato import bridge, inputs, keys
from plato.rotation import map_states
from test_plato import GEMMA, QWEN, from_cache, tiny_model

LIMIT, CENTROID_PROMPTS, LAYER = 6, 4, 2           # 6 items (3 pairs), 4 centroid prompts, layer 2 of 6
EVAL_BANK = bridge.REPO / "experiments" / "prompt_bank" / "data" / "evaltype" / "city_values"     # BridgeEvalsSpec.md


# --- pieces --------------------------------------------------------------------------------------------------

def test_mapping_commutes_with_the_mean():
    rng = np.random.default_rng(0)
    za, zb = rng.normal(size=(200, 12)), rng.normal(size=(200, 16))
    states = rng.normal(size=(30, 12))
    for key in (keys.fit({"map": "rotation"}, za, zb), keys.fit({"map": "linear", "ridge": 0.01}, za, zb)):
        assert np.allclose(map_states(key, states.mean(0, keepdims=True))[0], map_states(key, states).mean(0))


def test_shuffled_orders_are_never_the_identity():
    for seed in range(500):
        perm = bridge.shuffled_order(25, seed)
        assert sorted(perm) == list(range(25)) and (perm != np.arange(25)).any()
    assert (bridge.shuffled_order(2, 0) == [1, 0]).all()          # n = 2 has one non-identity order
    assert (bridge.shuffled_order(25, 3) == bridge.shuffled_order(25, 3)).all()


def test_reduced_k_follows_the_projection():
    now, deadline = 1000.0, 1000.0 + 3600
    assert bridge.reduced_k(19, 2, 300, now, deadline) == 9        # 17 more pairs x 5 min > 1 h
    assert bridge.reduced_k(19, 2, 200, now, deadline) == 19       # 17 x 200 s < 1 h
    assert bridge.reduced_k(19, 12, 1000, now, deadline) == 12     # never below the pairs already started
    assert bridge.reduced_k(9, 2, 1e6, now, deadline) == 9


def test_alan_args_are_mains_own_defaults():
    args = bridge.alan_args(bridge.alan_argv("some/model", Path("/tmp/x"), "q8", 12))
    assert args.site_layers == [12] and args.tag == "q8" and args.absolute and args.stages == ["centroids"]
    assert args.centroid_split == "extraction" and args.bank == bridge.BANK and args.centroid_bank == bridge.CENTROID_BANK
    assert args.controls is None and args.n_shuffles == 0 and not args.extra_arms and not args.gen_check and not args.damage
    assert (args.batch, args.meta_out, args.template) == (50, "meta_expq8.json", "bank")   # main()'s defaults
    with pytest.raises(SystemExit):
        bridge.alan_args(["--model", "m"])                          # main()'s own checks: --out is required
    assert args.split == "verification"
    evals = bridge.alan_args(bridge.alan_argv("m", Path("/tmp/x"), "pk", 20, (), EVAL_BANK, "transfer"))
    assert evals.bank == EVAL_BANK and evals.split == "transfer" and evals.centroid_bank == bridge.CENTROID_BANK
    assert evals.absolute and evals.centroid_split == "extraction" and evals.site_layers == [20]


def test_preflight_on_both_real_tokenizers(tmp_path):
    for name in (QWEN, GEMMA):
        tok_dir = _cached_snapshot(name)
        assert bridge.preflight(tok_dir, tmp_path), json.loads(next(tmp_path.glob("preflight_*.json")).read_text())
    result = json.loads((tmp_path / f"preflight_{Path(_cached_snapshot(GEMMA)).name}.json").read_text())
    assert result["n_items"] == 200 and result["n_rewrites_checked"] == 25 * (200 + result["n_centroid_bank_prompts"])


def test_preflight_on_an_eval_type_bank(tmp_path):
    """BridgeEvalsSpec.md §6: every rewrite of an eval-type item ends on the item's own unit (Alan's stage writes
    the absolute target in it), and the centroid bank's rewrites on " years"."""
    tok_dir = _cached_snapshot(GEMMA)
    assert bridge.preflight(tok_dir, tmp_path, EVAL_BANK, "transfer")
    result = json.loads(next(tmp_path.glob("preflight_*.json")).read_text())
    assert result["n_items"] == 160 and result["split"] == "transfer" and result["n_failures"] == 0
    units = {r["horizon_unit"] for r in bridge.read_jsonl(EVAL_BANK / "prompts.jsonl")}
    assert {"years", "months"} <= units                              # not only " years" is checked
    assert not bridge.preflight(tok_dir, tmp_path, EVAL_BANK, "verification")      # no such split: not ok


def test_preflight_reports_a_model_pbank_cannot_load(tmp_path):
    """Mistral-7B-Instruct-v0.3: its template renders the bank's prompts and " years" is last, but pbank's
    LocalChatModel knows no end-of-turn token for it, so Alan's stage cannot load it (§8: not run, not adapted)."""
    tok_dir = _cached_snapshot("mistralai/Mistral-7B-Instruct-v0.3")
    assert not bridge.preflight(tok_dir, tmp_path)
    result = json.loads((tmp_path / f"preflight_{Path(tok_dir).name}.json").read_text())
    assert result["chat_template_renders"] and result["n_failures"] == 0 and not result["pbank_end_of_turn_known"]


def _cached_snapshot(name):
    from huggingface_hub import snapshot_download
    return from_cache(snapshot_download, name, allow_patterns=["*.json", "*.jinja", "*.model", "*.txt"])


# --- Alan's stage end to end on tiny models ------------------------------------------------------------------

class TinyChatModel:
    """Stands in for pbank's LocalChatModel: a tiny random model behind the real tokenizer and chat template."""

    def __init__(self, model_id, allow_offload=False):
        from transformers import AutoTokenizer
        self.model_id = model_id
        self.tok = from_cache(AutoTokenizer.from_pretrained, model_id)
        self.tok.padding_side = "left"
        self.model = tiny_model(model_id)
        self.input_device = "cpu"

    chat_text = bridge.local_model.LocalChatModel.chat_text

    def describe(self):
        return {"model_id": self.model_id, "tiny": True}


def write_base_replies(out, model_id, bank=bridge.BANK, split="verification"):
    """A random model does not answer "I choose: <label>", so the unedited generation the stage reads its openings
    from is written beforehand (Session uses a saved one): items alternate near and far."""
    from transformers import AutoTokenizer
    tok = from_cache(AutoTokenizer.from_pretrained, model_id)
    recs = [r for r in bridge.read_jsonl(bank / "prompts.jsonl") if r["split"] == split][:LIMIT]
    replies = []
    for n, r in enumerate(recs):
        far = r["labels"][1] if r["near_first"] else r["labels"][0]
        label = far if n % 2 else next(q for q in r["labels"] if q != far)
        answer = f"I choose: {label} My reasoning: none."
        replies.append({"answer": answer, "choice": "far" if label == far else "near", "status": "ok",
                        "n_generated": 9, "generated_ids": tok(answer, add_special_tokens=False)["input_ids"]})
    out.mkdir(parents=True, exist_ok=True)
    (out / "generation.jsonl").write_text(json.dumps({"arm": "unsteered", "layer": None, "replies": replies}) + "\n")


STEER_ARGS = ["--limit", str(LIMIT), "--centroid-prompts", str(CENTROID_PROMPTS), "--batch", "8"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Source runs of tiny Qwen3 (A) and tiny Gemma 4 (B), and recipient runs A -> A, A -> B and B -> A."""
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(4)                    # tiny matrices: more threads only contend (14 threads: 25x slower)
    mp = pytest.MonkeyPatch()
    mp.setattr(bridge.steer_horizon, "LocalChatModel", TinyChatModel)
    rows = inputs.chat_anchor_rows()[::40]                     # 65 anchors, 52 for training: rank > d = 64
    mp.setattr(inputs, "chat_anchor_rows", lambda: rows)
    root = tmp_path_factory.mktemp("bridge")
    models = {"A": QWEN, "B": GEMMA}
    for name, model in models.items():
        write_base_replies(root / f"src_{name}", model)
        bridge.run_source(model, root / f"src_{name}", f"s{name}", LAYER, STEER_ARGS)
    for src, rec, k in (("A", "A", 2), ("A", "B", 1), ("B", "A", 1)):
        out = root / f"rec_{src}{rec}"
        write_base_replies(out, models[rec])
        assert bridge.run_recipient(models[rec], out, f"s{src}", root / f"src_{src}" / f"centroids_s{src}.npz",
                                    f"L{LAYER:02d}", root / f"src_{src}" / f"anchors_L{LAYER}.npz", LAYER,
                                    nulls=k, extra=STEER_ARGS)
    # BridgeEvalsSpec.md: A -> B again on an eval-type bank, with A -> B's key and mapped centroids reused
    out = root / "rec_AB_eval"
    write_base_replies(out, GEMMA, EVAL_BANK, "transfer")
    assert bridge.run_recipient(GEMMA, out, "sA", root / "src_A" / "centroids_sA.npz", f"L{LAYER:02d}",
                                root / "src_A" / f"anchors_L{LAYER}.npz", LAYER, nulls=1, extra=STEER_ARGS,
                                bank=EVAL_BANK, split="transfer", reuse=root / "rec_AB")
    yield root, mp
    mp.undo()
    torch.set_num_threads(threads)


def rows_of(out, exp="pk"):
    return [r for r in bridge.read_jsonl(out / "readout.jsonl") if r["exp"] == exp]


def by_arm(rows, arm):
    return {r["x"]: np.array(r["y"], float) for r in rows if r["arm"] == arm}


def test_anchors_round_trip_through_chat_pairs(runs):
    root, _ = runs
    z = bridge.load_anchors(root / "src_A" / f"anchors_L{LAYER}.npz")
    assert list(z["fracs"]) == [bridge.KEY_FRAC] and int(z["layer"]) == LAYER and z["states"].shape[1:3] == (1, 6)
    za, zb = keys.chat_pairs({"chat": z}, {"chat": z}, bridge.KEY_FRAC, keys.SUBSETS["words"], train=True)
    assert len(za) > 64 and np.array_equal(za, zb)


def test_identity_bridge_reproduces_alans_replace(runs):
    """§6: the same model as source and recipient, with the key keys.choose fits on its own anchors (the
    identity), gives replace rows equal to Alan's replace rows."""
    root, _ = runs
    out = root / "rec_AA"
    key = {k: v.astype(np.float64) for k, v in np.load(out / "key_sA.npz").items()}
    src = np.load(root / "src_A" / "centroids_sA.npz")[f"L{LAYER:02d}"]
    assert np.allclose(map_states(key, src), src, atol=1e-4 * np.abs(src).max())
    assert np.array_equal(np.load(out / "centroids_pk.npz")[f"L{LAYER:02d}"], src)   # same centroids, two processes
    rows = rows_of(out)
    ours, alans = by_arm(rows, "replace_sA"), by_arm(rows, "replace")
    assert sorted(ours) == sorted(alans) == bridge.TARGETS
    unedited = np.array(next(r for r in bridge.read_jsonl(out / "readout.jsonl") if r["arm"] == "unsteered")["y"])
    effect = max(np.abs(alans[t] - unedited).max() for t in bridge.TARGETS)    # what replace does at all
    gap = max(np.abs(ours[t] - alans[t]).max() for t in bridge.TARGETS)
    assert effect > 1e-3 and gap < 1e-3 * effect, (effect, gap)
    # and the arms are all there: primary, secondary, two draws of each null family, 25 targets each
    for arm in ("replace_sA", "moveto_sA", "shufmap0", "shufmap1", "shufkey0", "shufkey1"):
        assert sorted(by_arm(rows, arm)) == bridge.TARGETS, arm
    # moveto of an identity map is Alan's moveto
    for t in bridge.TARGETS:
        assert np.allclose(by_arm(rows, "moveto_sA")[t], by_arm(rows, "moveto")[t], atol=1e-4)
    assert not np.allclose(by_arm(rows, "shufmap0")[1.0], ours[1.0], atol=1e-4)


def test_null_keys_differ_from_the_real_key(runs):
    root, _ = runs
    out = root / "rec_AA"
    src = {"chat": bridge.load_anchors(root / "src_A" / f"anchors_L{LAYER}.npz")}
    rec = {"chat": bridge.load_anchors(out / f"anchors_L{LAYER}.npz")}
    choice = json.loads((out / "key_sA.json").read_text())["choice"]
    za, zb = keys.chat_pairs(src, rec, bridge.KEY_FRAC, keys.SUBSETS[choice["positions"]], train=True)
    real = keys.fit(choice, za, zb)
    centroids = np.load(root / "src_A" / "centroids_sA.npz")[f"L{LAYER:02d}"]
    mapped = map_states(real, centroids)
    for j in range(5):
        null = map_states(bridge.shuffled_anchor_key(choice, za, zb, j), centroids)
        assert np.linalg.norm(null - mapped) > 0.1 * np.linalg.norm(mapped - mapped.mean(0))
    assert np.array_equal(map_states(bridge.shuffled_anchor_key(choice, za, zb, 3), centroids),
                          map_states(bridge.shuffled_anchor_key(choice, za, zb, 3), centroids))


def test_swapped_roles_across_architectures(runs):
    """Qwen3 centroids into Gemma 4 and Gemma 4 centroids into Qwen3: the same code, other widths."""
    root, _ = runs
    for src, rec, d_rec in (("A", "B", 64), ("B", "A", 64)):
        out = root / f"rec_{src}{rec}"
        mapped = np.load(out / f"mapped_s{src}.npz")
        assert mapped["mapped"].shape == (25, d_rec)
        rows = rows_of(out)
        for arm in (f"replace_s{src}", f"moveto_s{src}", "shufmap0", "shufkey0", "replace", "moveto", "own"):
            assert sorted(by_arm(rows, arm)) == bridge.TARGETS, (src, rec, arm)
        record = json.loads((out / f"bridge_s{src}.json").read_text())
        assert record["k_final"] == 1 and not record["stopped_at_deadline"]
    # a source's anchors and a recipient's own anchors at the same model are the same file format and values
    a_src = bridge.load_anchors(root / "src_A" / f"anchors_L{LAYER}.npz")
    a_rec = bridge.load_anchors(root / "rec_BA" / f"anchors_L{LAYER}.npz")
    assert np.array_equal(a_src["states"], a_rec["states"])


def test_eval_type_run_reuses_the_key_and_mapped_centroids(runs):
    root, _ = runs
    out, forward = root / "rec_AB_eval", root / "rec_AB"
    assert np.array_equal(np.load(out / "mapped_sA.npz")["mapped"], np.load(forward / "mapped_sA.npz")["mapped"])
    key = json.loads((out / "key_sA.json").read_text())
    assert key["reused_from"] == str(forward) and key["choice"] == json.loads((forward / "key_sA.json").read_text())["choice"]
    assert not (out / f"anchors_L{LAYER}.npz").exists() and not (out / "key_sA.npz").exists()    # nothing refit
    record = json.loads((out / "bridge_sA.json").read_text())
    assert record["bank"] == str(EVAL_BANK) and record["split"] == "transfer" and record["reused_key_from"] == str(forward)
    items = bridge.read_jsonl(out / "items.jsonl")
    assert len(items) == LIMIT and all(it["uid"].startswith("city_values_") for it in items)
    rows = rows_of(out)
    for arm in ("replace_sA", "moveto_sA", "shufmap0", "shufkey0", "replace", "moveto", "own"):
        assert sorted(by_arm(rows, arm)) == bridge.TARGETS, arm


def test_load_saved_key_refuses_anything_but_the_saved_mapping(runs, tmp_path):
    root, _ = runs
    forward = root / "rec_AB"
    points = np.load(root / "src_A" / "centroids_sA.npz")[f"L{LAYER:02d}"].astype(np.float64)
    chosen, mapped = bridge.load_saved_key(forward, "sA", LAYER, points)
    assert np.array_equal(mapped, np.load(forward / "mapped_sA.npz")["mapped"])
    assert chosen["choice"] == json.loads((forward / "key_sA.json").read_text())["choice"]
    with pytest.raises(SystemExit):
        bridge.load_saved_key(forward, "sA", LAYER, points * (1 + 1e-9))           # other source centroids
    with pytest.raises(SystemExit):
        bridge.load_saved_key(forward, "sA", LAYER + 1, points)                     # another layer's key
    for name in ("key_sA.json", "key_sA.npz", "mapped_sA.npz"):
        (tmp_path / name).write_bytes((forward / name).read_bytes())
    z = dict(np.load(tmp_path / "mapped_sA.npz"))
    z["mapped"] = z["mapped"] * (1 + 1e-15)                                        # rounding: accepted, and the
    np.savez(tmp_path / "mapped_sA.npz", **z)                                       # saved vectors are what is used
    assert np.array_equal(bridge.load_saved_key(tmp_path, "sA", LAYER, points)[1], z["mapped"])
    z["mapped"] = z["mapped"] * (1 + 1e-6)
    np.savez(tmp_path / "mapped_sA.npz", **z)
    with pytest.raises(SystemExit):
        bridge.load_saved_key(tmp_path, "sA", LAYER, points)                        # another key's mapping


def test_resume_skips_done_arms_and_deadline_stops_new_ones(runs):
    root, _ = runs
    out = root / "rec_AA"
    before = (out / "readout.jsonl").read_text()
    args = (QWEN, out, "sA", root / "src_A" / "centroids_sA.npz", f"L{LAYER:02d}",
            root / "src_A" / f"anchors_L{LAYER}.npz", LAYER)
    assert bridge.run_recipient(*args, nulls=2, extra=STEER_ARGS)               # resumed: every row is there
    assert (out / "readout.jsonl").read_text() == before
    assert not bridge.run_recipient(*args, nulls=3, deadline=time.time() - 1, extra=STEER_ARGS)
    assert (out / "readout.jsonl").read_text() == before                         # shufmap2 never started
    record = json.loads((out / "bridge_sA.json").read_text())
    assert record["stopped_at_deadline"] and [a["arm"] for a in record["arms_run"]].count("shufmap1") == 1


def test_more_nulls_adds_only_the_missing_draws_as_run_recipient_would(runs, tmp_path):
    """plato/bridge_more_nulls.py on a run whose §7 drop kept 2 draws: draws 2 and 3 are added, the earlier rows stay
    as they were, and the new rows equal the ones bridge.run_recipient writes when it runs all 4 draws itself."""
    import shutil
    from plato import bridge_more_nulls
    root, _ = runs
    source = (root / "src_A" / "centroids_sA.npz", f"L{LAYER:02d}", root / "src_A" / f"anchors_L{LAYER}.npz")
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    for out in (ours, theirs):
        shutil.copytree(root / "rec_AA", out)
    record = json.loads((ours / "bridge_sA.json").read_text())
    record["k_reduced_to"] = 2                                  # as the forward run's §7 drop left its record
    (ours / "bridge_sA.json").write_text(json.dumps(record))
    before = (ours / "readout.jsonl").read_text()

    assert bridge_more_nulls.check(ours, "sA", *source, nulls=4)
    assert bridge_more_nulls.run(QWEN, ours, "sA", *source, nulls=4, extra=STEER_ARGS)
    after = (ours / "readout.jsonl").read_text()
    assert after.startswith(before)
    added = [json.loads(line) for line in after[len(before):].splitlines()]
    assert sorted({r["arm"] for r in added}) == ["shufkey2", "shufkey3", "shufmap2", "shufmap3"]
    assert len(added) == 4 * len(bridge.TARGETS)
    record = json.loads((ours / "bridge_sA.json").read_text())
    assert record["k_final"] == 4 and "k_reduced_to" not in record and record["forward_run"]["k_reduced_to"] == 2

    assert bridge.run_recipient(QWEN, theirs, "sA", source[0], source[1], source[2], LAYER, nulls=4, extra=STEER_ARGS)
    theirs_rows = rows_of(theirs)
    for arm in ("shufmap2", "shufmap3", "shufkey2", "shufkey3"):
        mine, reference = by_arm(added, arm), by_arm(theirs_rows, arm)
        assert sorted(mine) == sorted(reference) == bridge.TARGETS
        assert all(np.allclose(mine[t], reference[t], atol=1e-6) for t in bridge.TARGETS), arm


# --- scoring on planted readouts -------------------------------------------------------------------------------

def planted_run(out, q8_follows, k=19, seed=0, replace_follows=0.9):
    """A recipient run directory: 40 high-return items (20 pairs); replace follows 90% of targets, unedited half,
    the nulls ~55%; replace_q8 follows q8_follows."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True)
    n = 40
    d_far = 10 ** rng.uniform(0, 2, n)
    items = [{"uid": f"u{i}", "pair_id": f"v{i // 2:03d}", "near_first": bool(i % 2), "regime": "both",
              "rstar": 0.2, "l": float(rng.normal()), "d_far": float(d_far[i]), "selection_half": bool(i // 2 % 2)}
             for i in range(n)]
    (out / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    rows = [{"exp": "0", "arm": "unsteered", "layer": None, "x": 0.0, "where": "", "y": list(rng.normal(size=n))}]
    sign = lambda t: np.sign(t - np.log10(d_far))

    def arm(name, share, layer=20):
        for t in bridge.TARGETS:
            hit = rng.random(n) < share
            y = np.where(hit, 1, -1) * sign(t) * rng.uniform(2, 6, n)
            rows.append({"exp": "pk", "arm": name, "layer": layer, "x": t, "where": "last", "y": list(y)})
    arm("replace", replace_follows)
    arm("moveto", 0.85)
    arm("text", 0.92, layer=None)
    arm("replace_q8", q8_follows)
    arm("moveto_q8", q8_follows)
    for j in range(k):
        arm(f"shufmap{j}", 0.55)
        arm(f"shufkey{j}", 0.55)
    (out / "readout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "bridge_q8.json").write_text(json.dumps({"k_planned": 19, "k_final": 19, "layer": 20}))
    return out


def test_score_passes_a_clear_transfer_and_fails_a_null_like_one(tmp_path):
    families = dict(bridge.report_card.NULL_FAMILIES)
    good = bridge.score(planted_run(tmp_path / "good", 0.8), "q8", "pk", 20, tmp_path / "good.json", B=300)
    arm = good["arms"]["replace_q8"]
    assert arm["transfers"] is True and arm["rule"]["nulls_complete"]
    assert all(arm["rule"]["above_every_null"].values()) and arm["minus_unedited"]["lo"] > 0
    assert all(arm["nulls"][f]["K"] == 19 and arm["nulls"][f]["p"] == pytest.approx(0.05) for f in bridge.BRIDGE_NULLS)
    share = arm["transfer_share"]
    assert 0.5 < share["est"] < 0.9 and share["lo"] < share["est"] < share["hi"] and arm["transfer_strength"] == "strong"
    assert (tmp_path / "good" / "card_pk_q8_L20.md").read_text().count("shuffled map") >= 2
    bad = bridge.score(planted_run(tmp_path / "bad", 0.55, seed=1), "q8", "pk", 20, tmp_path / "bad.json", B=300)
    assert bad["arms"]["replace_q8"]["transfers"] is False
    assert bad["arms"]["replace_q8"]["transfer_strength"] == "weak"
    assert bridge.report_card.NULL_FAMILIES == families           # Augusto's module left as it was


def test_inclusion_rule_scores_only_recipients_whose_own_edit_steers(tmp_path):
    steers = bridge.score(planted_run(tmp_path / "a", 0.8), "q8", "pk", None, tmp_path / "a.json", B=300,
                          inclusion_rule=True)
    assert steers["layer"] == 20 and steers["inclusion"]["included"]                  # layer from bridge_q8.json
    assert steers["inclusion"]["own_replace_minus_unedited"]["lo"] > 0 and steers["arms"]["replace_q8"]["transfers"]
    flat = bridge.score(planted_run(tmp_path / "b", 0.8, replace_follows=0.5), "q8", "pk", None, tmp_path / "b.json",
                        B=300, inclusion_rule=True)
    assert not flat["inclusion"]["included"] and flat["inclusion"]["note"].startswith("own edit does not steer")
    assert all(arm["transfers"] is None for arm in flat["arms"].values())
    forward = bridge.score(tmp_path / "b", "q8", "pk", 20, tmp_path / "c.json", B=300)  # the forward run: no rule
    assert "inclusion" not in forward and forward["arms"]["replace_q8"]["transfers"] is not None


def test_score_leaves_the_rule_undecided_with_too_few_nulls(tmp_path):
    out = planted_run(tmp_path / "short", 0.8, k=5)
    assert bridge.score(out, "q8", "pk", 20, tmp_path / "r.json", B=200)["arms"]["replace_q8"]["transfers"] is None


def test_score_validity_checks_from_files(tmp_path):
    out = planted_run(tmp_path / "v", 0.8)
    rng = np.random.default_rng(0)
    c = rng.normal(size=(25, 32)) * 10
    np.savez(out / "centroids_pk.npz", targets=np.array(bridge.TARGETS), L20=c)
    np.savez(tmp_path / "m1_close.npz", targets=np.array(bridge.TARGETS), L20=c * (1 + 1e-3))
    np.savez(tmp_path / "m1_far.npz", targets=np.array(bridge.TARGETS), L20=c + rng.normal(size=c.shape) * 2)
    pre = tmp_path / "preflight_x.json"
    pre.write_text(json.dumps({"tokenizer": "x", "ok": True, "n_failures": 0}))
    r = bridge.score(out, "q8", "pk", 20, tmp_path / "r.json", m1=tmp_path / "m1_close.npz", preflights=[pre], B=200)
    checks = r["validity"]["checks"]
    assert checks["centroids_match_m1"]["holds"] and checks["years_last_token"]["holds"]
    assert checks["replace_reproduces_main_run"]["holds"] == (checks["replace_reproduces_main_run"]["here"]["lo"]
                                                               <= 0.905 <= checks["replace_reproduces_main_run"]["here"]["hi"])
    r = bridge.score(out, "q8", "pk", 20, tmp_path / "r.json", m1=tmp_path / "m1_far.npz", preflights=[pre], B=200)
    assert not r["validity"]["checks"]["centroids_match_m1"]["holds"] and not r["validity"]["all_hold"]


def test_score_on_an_eval_type_bank_has_no_main_run_share(tmp_path):
    """BridgeEvalsSpec.md §6: the 90.5% is the main run's on t0_eval_s1; on an eval-type bank only the centroid check
    against m1 (the centroids still come from t0_s0) and the preflight decide validity."""
    out = planted_run(tmp_path / "e", 0.8, replace_follows=0.6)         # 0.905 is outside replace's interval
    (out / "bridge_q8.json").write_text(json.dumps({"k_planned": 19, "k_final": 19, "layer": 20,
                                                    "bank": "/workspace/x/evaltype/city_values"}))
    c = np.random.default_rng(0).normal(size=(25, 32)) * 10
    np.savez(out / "centroids_pk.npz", targets=np.array(bridge.TARGETS), L20=c)
    np.savez(tmp_path / "m1.npz", targets=np.array(bridge.TARGETS), L20=c * (1 + 1e-3))
    pre = tmp_path / "preflight_x.json"
    pre.write_text(json.dumps({"tokenizer": "x", "ok": True, "n_failures": 0}))
    r = bridge.score(out, "q8", "pk", 20, tmp_path / "r.json", m1=tmp_path / "m1.npz", preflights=[pre], B=200)
    checks = r["validity"]["checks"]
    assert checks["replace_reproduces_main_run"] is None and checks["centroids_match_m1"]["holds"]
    assert r["validity"]["all_hold"]
    (out / "bridge_q8.json").write_text(json.dumps({"k_planned": 19, "k_final": 19, "layer": 20}))   # t0_eval_s1
    r = bridge.score(out, "q8", "pk", 20, tmp_path / "r.json", m1=tmp_path / "m1.npz", preflights=[pre], B=200)
    assert not r["validity"]["checks"]["replace_reproduces_main_run"]["holds"] and not r["validity"]["all_hold"]


def test_evals_table_splits_by_variant_and_unit(tmp_path):
    from plato import bridge_evals_table
    out = planted_run(tmp_path / "run", 0.8)
    items = bridge.read_jsonl(out / "items.jsonl")
    variants = ["base", "swap", "twin", "base"]
    for n, it in enumerate(items):
        it["unit"] = "years" if n % 3 else "months"
    (out / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    bank = tmp_path / "bank"
    bank.mkdir()
    (bank / "prompts.jsonl").write_text("".join(json.dumps({"uid": it["uid"], "notes": {"variant": variants[n % 4]}})
                                                + "\n" for n, it in enumerate(items)))
    stats = bridge_evals_table.subset_stats(out, bank, B=200)
    assert stats["all"]["n_prompts"] == 40
    assert stats["twin (T0 template)"]["n_prompts"] + stats["base + swap"]["n_prompts"] == 40
    assert stats["unit years"]["n_prompts"] + stats["unit not years"]["n_prompts"] == 40
    assert stats["twin (T0 template)"]["n_prompts"] == 10
    for g in stats.values():
        assert 0.6 < g["replace_q8"]["est"] < 1 and g["replace_q8"]["lo"] <= g["replace_q8"]["est"] <= g["replace_q8"]["hi"]
    d = bridge_evals_table.direction_stats(out, B=200)
    assert d["n_pairs_far_fits"] + d["n_pairs_far_misses"] == stats["all"]["n_pairs"]
    for arm in ("replace_q8", "replace", "none"):
        assert d[arm]["balanced"]["est"] == pytest.approx((d[arm]["far_fits"]["est"] + d[arm]["far_misses"]["est"]) / 2)
    assert 0.4 < d["null max balanced (shuffled map)"] < 0.75 < d["replace_q8"]["balanced"]["est"]


# --- the box driver ------------------------------------------------------------------------------------------

def run_driver(tmp_path, out):
    driver = Path(__file__).resolve().parents[1] / "plato" / "box_driver_bridge.sh"
    env = {**os.environ, "DRY_RUN": "1", "BRIDGE_OUT": str(out), "BRIDGE_MODELS": str(tmp_path / "models"),
           "BRIDGE_PYTHON": "python", "HF_HOME": str(tmp_path / "hf")}
    return subprocess.run(["bash", str(driver), str(int(time.time()) + 4 * 3600)], env=env, capture_output=True,
                          text=True, timeout=120)


def test_box_driver_dry_run_steps_and_resume(tmp_path):
    out = tmp_path / "bridge"
    first = run_driver(tmp_path, out)
    assert first.returncode == 0, first.stdout + first.stderr
    dry = [line.split("DRY: ", 1)[1] for line in first.stdout.splitlines() if line.startswith("DRY: ")]
    steps = [line.split("-m plato.bridge ")[1].split()[0] for line in dry if "-m plato.bridge " in line]
    assert steps == ["preflight", "source", "recipient", "score"], dry
    models = tmp_path / "models"
    pre, source, recipient, score = [line for line in dry if "-m plato.bridge " in line]
    assert f"--tokenizer {models}/Qwen3-8B google/gemma-4-31B-it" in pre
    assert f"--model {models}/Qwen3-8B --out {out}/qwen --tag q8 --layer 12" in source
    assert (f"--model {models}/gemma-4-31B-it --out {out}/gemma --tag q8 --layer 20 --exp pk --source-centroids "
            f"{out}/qwen/centroids_q8.npz --source-centroid-key L12 --source-anchors {out}/qwen/anchors_L12.npz "
            "--nulls 19 --deadline") in recipient
    assert f"--run {out}/gemma --tag q8 --exp pk --layer 20" in score and f"--source-run {out}/qwen" in score
    assert f"--result {out}/bridge_result.json" in score and "centroids_m1.npz" in score
    assert any("hf_hub_download" in line and "main_20261204/centroids_m1.npz" in line for line in dry)
    assert not list(models.iterdir())                              # both models dropped after use
    again = run_driver(tmp_path, out)                              # resumed: only the score is left
    assert again.returncode == 0
    redo = [line for line in again.stdout.splitlines() if line.startswith("DRY: ") and "-m plato.bridge" in line]
    assert len(redo) == 1 and " score " in redo[0]


@pytest.mark.parametrize("name", ["plato6", "genpatch2", "main_20261204", "bridgeless/x"])
def test_box_driver_refuses_other_runs_results(tmp_path, name):
    assert run_driver(tmp_path, tmp_path / name).returncode == 2


# --- the reverse run's driver (BridgeSpec.md §8) ---------------------------------------------------------------

REVERSE = ["Qwen3-8B", "phi-4", "Mistral-7B-Instruct-v0.3"]


def run_rev_driver(tmp_path, out, hours=4.0):
    driver = Path(__file__).resolve().parents[1] / "plato" / "box_driver_bridge_rev.sh"
    env = {**os.environ, "DRY_RUN": "1", "BRIDGE_OUT": str(out), "BRIDGE_MODELS": str(tmp_path / "models"),
           "BRIDGE_PYTHON": "python", "HF_HOME": str(tmp_path / "hf"), "BRIDGE_SOURCE_DIR": str(tmp_path / "src")}
    return subprocess.run(["bash", str(driver), str(int(time.time() + hours * 3600))], env=env, capture_output=True,
                          text=True, timeout=120)


def bridge_steps(stdout):
    dry = [line.split("DRY: ", 1)[1] for line in stdout.splitlines() if line.startswith("DRY: ")]
    return [(line.split("-m plato.bridge ")[1].split()[0], line.split("--tokenizer " if " preflight " in line else
             "--model " if " recipient " in line else "--run ")[1].split()[0].split("/")[-1]) for line in dry]


def test_reverse_driver_dry_run_steps_and_resume(tmp_path):
    out = tmp_path / "bridge_rev"
    first = run_rev_driver(tmp_path, out)
    assert first.returncode == 0, first.stdout + first.stderr
    assert bridge_steps(first.stdout) == [(step, n) for n in REVERSE for step in ("preflight", "recipient", "score")]
    dry = first.stdout
    src = tmp_path / "src"
    assert (f"--tag g4 --exp pk --source-centroids {src}/centroids_m1.npz --source-centroid-key L20 "
            f"--source-anchors {src}/anchors_L20.npz --nulls 19 --deadline") in dry
    assert "--layer" not in dry                     # round(n_layers / 3) from each config, in the recipient step
    for n in REVERSE:
        assert (f"score --run {out}/{n} --tag g4 --exp pk --inclusion-rule --preflight {out}/{n}/preflight_{n}.json "
                f"--result {out}/{n}/bridge_result.json") in dry
    assert "--m1" not in dry and "gemma" not in dry.lower()      # no Gemma GPU work, no main-run checks
    assert not list((tmp_path / "models").iterdir())
    again = run_rev_driver(tmp_path, out)
    assert again.returncode == 0 and bridge_steps(again.stdout) == []


def test_reverse_driver_skips_recipients_without_enough_time(tmp_path):
    out = tmp_path / "bridge_rev"
    done = run_rev_driver(tmp_path, out, hours=1.0)          # 60 min: Qwen and Mistral need 50, phi-4 75
    assert done.returncode == 0, done.stdout + done.stderr
    assert {n for _, n in bridge_steps(done.stdout)} == {"Qwen3-8B", "Mistral-7B-Instruct-v0.3"}
    skipped = json.loads((out / "phi-4" / "bridge_result.json").read_text())
    assert skipped == {"recipient": "microsoft/phi-4", "tag": "g4", "not_run": "not enough time left before the GPU deadline"}
    late = run_rev_driver(tmp_path, tmp_path / "bridge_rev2", hours=0.5)
    assert bridge_steps(late.stdout) == [] and len(list((tmp_path / "bridge_rev2").glob("*/bridge_result.json"))) == 3


@pytest.mark.parametrize("name", ["bridge", "plato6", "main_20261204"])
def test_reverse_driver_refuses_other_runs_results(tmp_path, name):
    assert run_rev_driver(tmp_path, tmp_path / name).returncode == 2


# --- the eval-type run's driver (BridgeEvalsSpec.md) -------------------------------------------------------------

EVAL_TYPES = ["city_values", "public_health", "coding_agent", "role_fund_manager"]


def run_evals_driver(tmp_path, out, hours=16.0):
    driver = Path(__file__).resolve().parents[1] / "plato" / "box_driver_bridge_evals.sh"
    env = {**os.environ, "DRY_RUN": "1", "BRIDGE_OUT": str(out), "BRIDGE_MODELS": str(tmp_path / "models"),
           "BRIDGE_PYTHON": "python", "HF_HOME": str(tmp_path / "hf"), "BRIDGE_SOURCE_DIR": str(tmp_path / "src")}
    return subprocess.run(["bash", str(driver), str(int(time.time() + hours * 3600))], env=env, capture_output=True,
                          text=True, timeout=120)


def evals_steps(stdout):
    dry = [line.split("DRY: ", 1)[1] for line in stdout.splitlines() if line.startswith("DRY: ")]
    return [(line.split("-m plato.bridge ")[1].split()[0], line.split("--out " if " score " not in line else "--run ")
             [1].split()[0].split("/")[-1]) for line in dry if "-m plato.bridge " in line]


def test_evals_driver_dry_run_steps_and_resume(tmp_path):
    out = tmp_path / "bridge_evals"
    first = run_evals_driver(tmp_path, out)
    assert first.returncode == 0, first.stdout + first.stderr
    assert evals_steps(first.stdout) == [(step, t) for t in EVAL_TYPES for step in ("preflight", "recipient", "score")]
    dry, src, models = first.stdout, tmp_path / "src", tmp_path / "models"
    banks = bridge.REPO / "experiments" / "prompt_bank" / "data" / "evaltype"
    for t in EVAL_TYPES:
        assert (f"preflight --tokenizer {models}/gemma-4-31B-it --out {out}/{t} --bank {banks}/{t} --split transfer"
                in dry)
        assert (f"recipient --model {models}/gemma-4-31B-it --out {out}/{t} --tag q8 --layer 20 --exp pk "
                f"--source-centroids {src}/qwen/centroids_q8.npz --source-centroid-key L12 --source-anchors "
                f"{src}/qwen/anchors_L12.npz --nulls 19 --deadline") in dry
        assert f"--bank {banks}/{t} --split transfer --reuse {src}/gemma" in dry
        assert (f"score --run {out}/{t} --tag q8 --exp pk --layer 20 --m1 {out}/m1/steering/results/main_20261204/"
                f"centroids_m1.npz --preflight {out}/{t}/preflight_gemma-4-31B-it.json "
                f"--result {out}/{t}/bridge_result.json") in dry
    assert "Qwen3-8B --out" not in dry and " source " not in dry          # no Qwen GPU work
    # type i may run until the deadline minus 135 min per later type (§7's rate check uses the same deadline)
    deadlines = [int(line.split("--deadline ")[1].split()[0]) for line in dry.splitlines() if " recipient " in line]
    assert [b - a for a, b in zip(deadlines, deadlines[1:])] == [135 * 60] * 3
    assert not list(models.iterdir())                              # Gemma dropped at the end
    again = run_evals_driver(tmp_path, out)
    assert again.returncode == 0 and evals_steps(again.stdout) == []


def test_evals_driver_skips_types_without_enough_time(tmp_path):
    out = tmp_path / "bridge_evals"
    done = run_evals_driver(tmp_path, out, hours=4.6)         # 276 min: 4 x 135 do not fit; the first two cannot start
    assert done.returncode == 0, done.stdout + done.stderr
    assert {t for _, t in evals_steps(done.stdout)} == {"coding_agent", "role_fund_manager"}
    for t in ("city_values", "public_health"):
        assert json.loads((out / t / "bridge_result.json").read_text()) == {
            "type": t, "tag": "q8", "not_run": "not enough time left before the GPU deadline"}


@pytest.mark.parametrize("name", ["bridge", "bridge_rev", "main_20261204"])
def test_evals_driver_refuses_other_runs_results(tmp_path, name):
    assert run_evals_driver(tmp_path, tmp_path / name).returncode == 2
