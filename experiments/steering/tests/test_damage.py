"""steer/damage.py and Runner.logprobs_from on the tiny model: the stored numbers against their definitions."""

import pytest
import torch

from steer import damage
from steer.edits import PatchEdit, RowEdit
from steer.hooks import at_prompt
from steer.layers import capture_all
from test_readout import setup  # noqa: F401  (fixture)


def test_scalars_against_the_definition():
    g = torch.Generator().manual_seed(0)
    none, text, edit = (torch.log_softmax(torch.randn(5, 30, generator=g), -1) for _ in range(3))
    s = damage.scalars(none, text, edit, [3, 7])
    kl = lambda p, q: float(sum((p[r].exp() * (p[r] - q[r])).sum() for r in range(4)) / 4)     # rows 0..3; row 4 is the slot
    assert s["kl_text"] == pytest.approx(kl(text, edit), rel=1e-5)
    assert s["kl_unedited"] == pytest.approx(kl(none, edit), rel=1e-5)
    assert s["kl_text_ref"] == pytest.approx(kl(none, text), rel=1e-5)
    mass = lambda lp: float(lp[4, 3].exp() + lp[4, 7].exp())
    assert s["label_mass"] == pytest.approx(mass(edit), rel=1e-5)
    assert s["health"] == pytest.approx(mass(edit) / mass(text), rel=1e-5)
    print(f"scalars: {s}")
    same = damage.scalars(none, text, text, [3, 7])            # an edit that acts exactly like the rewrite
    assert same["kl_text"] == 0 and same["health"] == 1 and same["kl_unedited"] == pytest.approx(same["kl_text_ref"])
    with pytest.raises(ValueError):
        damage.scalars(none, text[1:], edit, [3, 7])
    assert damage.same_tail([1, 2, 3], [1, 2, 3]) and not damage.same_tail([1, 2, 3], [1, 2])


def test_logprobs_from_is_the_readout_pass(setup):
    lcm, run, items = setup
    texts, starts = [items[0]["text"], items[1]["text"]], [5, 9]
    lp, tails = run.logprobs_from(texts, "a)/b)", starts)
    y, _ = run.forward(texts, "a)/b)", [items[0]["far_label"], items[1]["far_label"]], [items[0]["labels"], items[1]["labels"]])
    ids_ = run.label_ids["a)/b)"]
    for i, it in enumerate(items[:2]):
        seq = run.chat_ids(it["text"]) + run.openings["a)/b)"]
        assert lp[i].shape[0] == len(seq) - starts[i] and tails[i] == seq[starts[i] + 1:]
        assert float(lp[i].exp().sum(-1).sub(1).abs().max()) < 1e-4
        near = next(q for q in it["labels"] if q != it["far_label"])
        d = float(lp[i][-1, ids_[it["far_label"]]] - lp[i][-1, ids_[near]])
        assert d == pytest.approx(y[i], abs=1e-4)                       # the answer slot is the readout's position
        alone, _ = run.logprobs_from([it["text"]], "a)/b)", [starts[i]])
        gap = float((lp[i] - alone[0]).abs().max())
        print(f"row {i}: {lp[i].shape[0]} positions; slot label difference {d:+.4f} (readout {y[i]:+.4f}); "
              f"max |padded - alone| {gap:.2e}")
        assert gap < 1e-3


def test_damage_of_edits_through_the_pass(setup):
    lcm, run, items = setup
    it = items[0]
    site, layer = it["token_indices"][-1], 2
    seq = run.chat_ids(it["text"]) + run.openings["a)/b)"]
    with capture_all(lcm.model) as acts, torch.no_grad():
        lcm.model(input_ids=torch.tensor([seq]))
    own = acts[layer][0, site].clone()
    none, _ = run.logprobs_from([it["text"]], "a)/b)", [site])
    kw = lambda vec: {"edit": PatchEdit(), "x": 1.0, "layer": layer, "positions": at_prompt([[site]]),
                      "rows": [{"token_indices": [site], "donor": vec[None]}]}
    same, _ = run.logprobs_from([it["text"]], "a)/b)", [site], **kw(own))
    other, _ = run.logprobs_from([it["text"]], "a)/b)", [site], **kw(own + 5 * torch.randn(own.shape, generator=torch.Generator().manual_seed(1))))
    labels = run.label_ids["a)/b)"].values()
    s_same = damage.scalars(none[0], none[0], same[0], labels)
    s_other = damage.scalars(none[0], none[0], other[0], labels)
    print(f"own-activation patch: kl_unedited {s_same['kl_unedited']:.2e}, health {s_same['health']:.4f}; "
          f"random patch: kl_unedited {s_other['kl_unedited']:.3f}, health {s_other['health']:.3f}")
    assert s_same["kl_unedited"] < 1e-6 and s_same["health"] == pytest.approx(1, abs=1e-4)
    assert s_other["kl_unedited"] > 1e-3
    # before the site nothing changes: the pass from one token earlier differs from the unedited one only from the site on
    a, _ = run.logprobs_from([it["text"]], "a)/b)", [site - 1])
    b, _ = run.logprobs_from([it["text"]], "a)/b)", [site - 1], **kw(own + 5))
    assert float((a[0][0] - b[0][0]).abs().max()) < 1e-5 and float((a[0][1] - b[0][1]).abs().max()) > 1e-4
