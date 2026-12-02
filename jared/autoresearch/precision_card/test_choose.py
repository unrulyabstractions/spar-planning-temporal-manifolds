"""choose.py on the tiny random Qwen3 with the real tokenizer (evaluation/test_patching.py's fixtures)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "steering"), str(ROOT / "prompt_bank"), str(Path(__file__).parent)]
import choose  # noqa: E402
import replay_eval as rv  # noqa: E402
from test_patching import make_replayer, model, tok  # noqa: E402,F401  (fixtures)

torch = pytest.importorskip("torch")


def test_choose_reads_thinking_off_and_ranks_layer_and_mode(tok, model):
    rep, items = make_replayer(tok, model, ["7 years", "18.23 years", "3 months"], "horizon", reply_lens=(5, 9, 6))
    for n, (uid, b) in enumerate(rep.bank.items()):
        b.update(uid=uid, labels=["a)", "b)"] if n != 1 else ["1)", "2)"], near_first=bool(n % 2))
    rows = [choose.off_row(tok, rep.M.lcm.chat_text, rep.bank[it["uid"]]) for it in items]
    assert tok.decode(rows[0]["ids"]).endswith("</think>\n\nI choose:")
    assert tok.decode(rows[1]["ids"]).endswith("I choose: ") and tok.decode([rows[1]["far_id"]]) == "2"   # near first
    assert tok.decode([rows[0]["ids"][rows[0]["unit"]]]) == " years"
    assert tok.decode([rows[0]["far_id"]]) == " a" and tok.decode([rows[0]["near_id"]]) == " b"   # far first
    y = choose.readout(rep, rows)
    with torch.no_grad():
        lg = model(input_ids=torch.tensor([rows[2]["ids"]])).logits[0, -1]
    assert y[2] == pytest.approx(float(lg[rows[2]["far_id"]] - lg[rows[2]["near_id"]]), abs=1e-4)
    cached, rep._cache = rep._cache, {}
    rep.resp = {u: {"generated_ids": [1000]} for u in rep.bank}
    delta = rv.delta_basis(rep, ["u0", "u2"], "horizon_last", 1)
    states = rv.rung_states(rep, ["u0", "u2"], "horizon_last", 1)
    rep._cache = cached
    got = choose.conditions(rep, rep.bank, items, rows, 1, delta, states)
    assert set(got) == {"text", "full", "dpc4", "set", "shift"} and all(np.isfinite(v) for v in got.values())
    assert choose.choose({"8": {"set": 1.0, "shift": 2.0}, "16": {"set": 3.0, "shift": -1.0}}) == (16, "set")
