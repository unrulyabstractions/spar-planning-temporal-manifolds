"""The pre-registered phrase push (EvalsPreregPhraseSteer.md): implied.py's --pairs selection on the real T0 bank, and
phrase_steer.py's pair list and scoring on synthetic gencheck files (no model)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[2]
for sub in ("evaluation", "steering", "prompt_bank", "jared/autoresearch/scratch"):
    sys.path.insert(0, str(PROJECT / sub))
import implied  # noqa: E402
import nulls  # noqa: E402
import phrase_steer as ps  # noqa: E402

T0 = PROJECT / "prompt_bank" / "data" / "t0_s0"
NH = PROJECT / "prompt_bank" / "data" / "t0_s0_nohorizon"


@pytest.fixture(scope="module")
def t0_rows():
    return implied.read_jsonl(T0 / "prompts.jsonl")


def test_confirmatory_pairs_are_the_76_preregistered(t0_rows):
    conf = implied.select_pairs("confirmatory", t0_rows, NH)
    spent = implied.select_pairs("offset0", t0_rows, NH)
    verification = {r["pair_id"] for r in t0_rows if r["split"] == "verification"}
    assert len(conf) == 76 and len(set(conf)) == 76
    assert not set(conf) & set(spent)
    assert set(conf) | set(spent) == verification


def test_confirmatory_banks_match_the_spec(t0_rows):
    rows = implied.condition_rows(t0_rows, implied.select_pairs("confirmatory", t0_rows, NH))  # raises if no rung
    for condition in ("implied", "vague"):
        assert len(rows[condition]) == 152
        assert sum(r["correct_option"] == "far" for r in rows[condition]) == 84
    interior = implied.IMPLIED[1:-1]
    assert all(r["horizon"] in interior for r in rows["implied"])
    assert {r["horizon"] for r in rows["vague"]} == {"the short term", "the long term"}
    template = implied.TEMPLATE.format(rows["implied"][0]["horizon"])
    assert template in rows["implied"][0]["text"]


def test_pairs_file(t0_rows, tmp_path):
    f = tmp_path / "pairs.txt"
    f.write_text("v002 v003\n")
    assert implied.select_pairs(str(f), t0_rows, NH) == ["v002", "v003"]


def test_complete_pairs_keeps_order_and_drops_halves():
    items = [{"pair_id": p, "split": "verification"} for p in ("b", "b", "a", "a", "c")]
    items.append({"pair_id": "d", "split": "extraction"})
    assert ps.complete_pairs(items, ["a", "c", "b", "d", "e"]) == ["a", "b"]


# ------------------------------------------------------------------ score, on synthetic gencheck files

PUSH, NULLS = "trend@horizon_last", [f"covariance[{i}]@horizon_last" for i in range(9)]


def uids(n_pairs: int) -> list[str]:
    return [f"v{k:03d}-{order}" for k in range(n_pairs) for order in ("near-first", "far-first")]


def write_arm(gc: Path, name: str, ys: dict, forced=frozenset()):
    with open(gc / f"{name}.jsonl", "w") as f:
        for u, y in ys.items():
            f.write(json.dumps({"uid": u, "y": y, "forced": u in forced, "chose_far": y is not None and y > 0}) + "\n")


def make_run(root: Path, push_odd: dict, null_odd: list[dict], noop_y=0.0, noop_forced=frozenset(),
             push_forced=frozenset()) -> Path:
    """A gencheck directory whose arms have the given odd y per item: y+ = noop + odd, y- = noop - odd."""
    gc = root / "gencheck"
    gc.mkdir(parents=True)
    write_arm(gc, "none", {u: noop_y for u in push_odd}, noop_forced)
    for label, odd, forced in [(PUSH, push_odd, push_forced)] + [(n, o, frozenset()) for n, o in zip(NULLS, null_odd)]:
        write_arm(gc, f"{label}+", {u: noop_y + v for u, v in odd.items()}, forced)
        write_arm(gc, f"{label}-", {u: noop_y - v for u, v in odd.items()}, forced)
    return root


def null_items(items, seed):
    rng = np.random.default_rng(seed)
    return [{u: float(v) for u, v in zip(items, rng.normal(0, 1, len(items)) + shift)}
            for shift in np.linspace(-0.4, 0.4, 9)]


def test_a_large_push_passes_h1_and_matches_nulls_py(tmp_path):
    items = uids(30)
    push = {u: 2.0 + 0.1 * (i % 3) for i, u in enumerate(items)}
    nulls_odd = null_items(items, 0)
    run = make_run(tmp_path / "h1", push, nulls_odd)
    r = ps.hypothesis(run, PUSH, NULLS)
    null_means = [np.mean(list(n.values())) for n in nulls_odd]
    assert r["n_items"] == 60 and r["n_pairs"] == 30 and r["dropped"] == []
    assert r["push"]["mean"] == pytest.approx(np.mean(list(push.values())))
    assert r["nulls"]["odd_y"] == pytest.approx(null_means)
    assert r["p_prediction_interval"] == pytest.approx(nulls.prediction_interval_p(r["push"]["mean"], null_means))
    assert r["p_rank"] == pytest.approx(0.1)                     # the floor with K = 9
    per_item = {u: push[u] - np.mean([n[u] for n in nulls_odd]) for u in items}
    assert r["push_minus_mean_null"]["mean"] == pytest.approx(np.mean(list(per_item.values())))
    assert r["push_minus_mean_null"]["ci"] == pytest.approx(list(ps.pair_ci(per_item)))
    results = {"H1": r}
    ps.decide(results)
    assert r["pass"] and r["p_used"] == r["p_prediction_interval"]


def test_no_push_fails_and_an_incomplete_run_is_not_run(tmp_path):
    items = uids(20)
    run = make_run(tmp_path / "h1", {u: 0.0 for u in items}, null_items(items, 1))
    (run / "gencheck" / "covariance[8]@horizon_last-.jsonl").unlink()
    assert ps.hypothesis(run, PUSH, NULLS)["status"] == "not run"
    nulls_odd = null_items(items, 1)
    run2 = make_run(tmp_path / "h1b", {u: 0.0 for u in items}, nulls_odd)
    results = {"H1": ps.hypothesis(run2, PUSH, NULLS)}
    ps.decide(results)
    assert not results["H1"]["pass"]


def test_both_conditions_are_needed(tmp_path):
    """Beating the 9 nulls' spread (p) is not enough when the pair bootstrap's CI spans 0."""
    items = uids(4)
    noisy = {u: (8.0 if i // 2 % 2 else -6.0) for i, u in enumerate(items)}   # mean +1, pairs at +8 or -6
    tight_nulls = [{u: 0.01 * k for u in items} for k in range(-4, 5)]   # null means -0.04 .. +0.04
    r = ps.hypothesis(make_run(tmp_path / "a", noisy, tight_nulls), PUSH, NULLS)
    results = {"H1": r}
    ps.decide(results)
    assert r["p_prediction_interval"] < 0.05 and r["push_minus_mean_null"]["ci"][0] <= 0 and not r["pass"]


def test_holm_over_h2_and_h3_counts_an_unrun_one(tmp_path):
    items = uids(30)
    run = make_run(tmp_path / "h2", {u: 1.5 for u in items}, null_items(items, 2))
    results = {"H2": ps.hypothesis(run, PUSH, NULLS), "H3": {"status": "not run"}}
    ps.decide(results)
    p = results["H2"]["p_prediction_interval"]
    assert results["H2"]["p_used"] == pytest.approx(min(1.0, 2 * p))
    assert "pass" not in results["H3"]


def test_natural_and_damage(tmp_path):
    items = uids(10)
    push = {u: 1.0 for u in items}
    forced_noop = {items[0], items[1]}
    forced_push = {items[2]}
    run = make_run(tmp_path / "h1", push, null_items(items, 3), noop_y=-2.0, noop_forced=forced_noop,
                   push_forced=forced_push)
    r = ps.hypothesis(run, PUSH, NULLS)
    assert r["natural"]["push"]["n"] == 17                        # 20 items minus the 3 forced
    assert r["natural"]["nulls_n"] == [18] * 9                    # only the noop's 2
    assert r["damage"]["+"]["dy_vs_noop"]["mean"] == pytest.approx(1.0)
    assert r["damage"]["-"]["dy_vs_noop"]["mean"] == pytest.approx(-1.0)
    assert r["damage"]["+"]["dy_vs_noop"]["n"] == 17
    assert r["damage"]["+"]["forced_rate"] == pytest.approx(1 / 20)
    assert r["noop"]["forced_rate"] == pytest.approx(2 / 20)


def test_score_cli_writes_the_table_and_the_contrast(tmp_path):
    items = uids(12)
    h1 = make_run(tmp_path / "implied", {u: 2.0 for u in items}, null_items(items, 4))
    h2 = make_run(tmp_path / "explicit", {u: 0.5 for u in items[:-2]}, null_items(items[:-2], 5))
    out = tmp_path / "analysis.json"
    ps.main(["score", f"H1={h1}", f"H2={h2}", "--out", str(out)])
    a = json.loads(out.read_text())
    assert a["results"]["H1"]["status"] == "run" and a["results"]["H2"]["status"] == "run"
    assert "H3" not in a["results"]
    assert a["h1_minus_h2"]["n"] == 22
    d1 = a["results"]["H1"]["per_item_push_minus_mean_null"]
    d2 = a["results"]["H2"]["per_item_push_minus_mean_null"]
    assert a["h1_minus_h2"]["mean"] == pytest.approx(np.mean([d1[u] - d2[u] for u in d2]))
    assert "| H3 vague | not run |" in a["table"]
