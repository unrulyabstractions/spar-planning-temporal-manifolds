"""steer/readout.py on a tiny random Qwen3 with a stand-in tokenizer (CPU): the readout against its definition,
padding, capture, edits through the readout pass; and read_openings on a real tokenizer (skipped if not cached)."""

import pytest
import torch

from steer.edits import LinearEdit, PatchEdit, RowEdit
from steer.hooks import at_prompt, steering
from steer.layers import capture_all, n_layers
from steer.readout import Runner, as_list, far_share, from_prompt_end, read_openings
from test_layers import tiny_qwen3


class Tok:
    """One token per character: id = 4 + (code point mod 120). Pad is 0."""
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [4 + ord(ch) % 120 for ch in text]}


class TinyLCM:
    def __init__(self):
        self.model, self.tok, self.input_device = tiny_qwen3(), Tok(), "cpu"

    def chat_text(self, text, thinking):
        assert thinking is False
        return "<u>" + text + "<a>"


TEXTS = ["choose a) or b): 7 years", "choose a) or b): 15 minutes!", "choose 1) or 2): 3 days", "choose a) or b): 2 y"]
STYLES = [["a)", "b)"], ["a)", "b)"], ["1)", "2)"], ["a)", "b)"]]


@pytest.fixture(scope="module")
def setup():
    lcm = TinyLCM()
    run = Runner(lcm, batch=2)
    run.openings = {"a)/b)": [10, 11, 12], "1)/2)": [10, 13]}
    run.label_ids = {"a)/b)": {"a)": 20, "b)": 21}, "1)/2)": {"1)": 22, "2)": 23}}
    items = [{"text": t, "labels": labs, "far_label": labs[k % 2], "token_indices": [len(t) - 2, len(t) - 1, len(t)]}
             for k, (t, labs) in enumerate(zip(TEXTS, STYLES))]
    return lcm, run, items


def direct(lcm, run, item):
    """y from one unpadded pass, by the definition."""
    style = "/".join(item["labels"])
    ids = torch.tensor([run.chat_ids(item["text"]) + run.openings[style]])
    with torch.no_grad():
        logits = lcm.model(input_ids=ids).logits[0, -1].float()
    near = next(q for q in item["labels"] if q != item["far_label"])
    return float(logits[run.label_ids[style][item["far_label"]]] - logits[run.label_ids[style][near]])


def test_readout_is_the_label_logit_difference_after_the_opening(setup):
    lcm, run, items = setup
    y = run.readout(items, [0, 1, 2, 3])
    ref = {n: direct(lcm, run, items[n]) for n in range(4)}
    for n in range(4):
        print(f"item {n} ({'/'.join(items[n]['labels'])}): y batched and padded {y[n]:+.6f}, one unpadded pass {ref[n]:+.6f}")
        assert y[n] == pytest.approx(ref[n], abs=1e-5)
    assert list(y) == [0, 1, 3, 2]                       # grouped by label style, then in order
    assert as_list({0: 1.0, 2: -1.0}, 4) == [1.0, None, -1.0, None]
    assert far_share([1.0, None, -1.0, 2.0], [True, True, True, False]) == 0.5


def test_capture_returns_the_activations_at_the_given_tokens(setup):
    lcm, run, items = setup
    y, acts = run.readout(items, [0, 1, 2, 3], capture_of=lambda n: items[n]["token_indices"])
    L = n_layers(lcm.model)
    for n in (1, 2):
        ids = torch.tensor([run.chat_ids(items[n]["text"]) + run.openings["/".join(items[n]["labels"])]])
        with torch.no_grad(), capture_all(lcm.model) as ref:
            lcm.model(input_ids=ids)
        diff = max(float((acts[n][layer] - ref[layer][0, items[n]["token_indices"]]).abs().max()) for layer in range(L + 1))
        print(f"item {n}: captured {tuple(acts[n].shape)}; max |captured - unpadded pass| over layers {diff:.2e}")
        assert acts[n].shape == (L + 1, 3, 32) and diff < 1e-5
    assert y == run.readout(items, [0, 1, 2, 3])
    with pytest.raises(ValueError):
        run.forward([items[0]["text"]], "a)/b)", ["a)"], [["a)", "b)"]], edit=PatchEdit(), capture=[[1]])


def test_edits_through_the_readout_pass(setup):
    lcm, run, items = setup
    which, layer = [0, 1, 3], 2
    idx = lambda n: items[n]["token_indices"]
    y0, acts = run.readout(items, which, capture_of=idx)

    def patch_from(source):
        def make(ns):
            rows = [{"token_indices": idx(n), "donor": acts[source(n)][layer]} for n in ns]
            return {"edit": PatchEdit(), "x": 1.0, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]), "rows": rows}
        return make

    y_self = run.readout(items, which, make_edit=patch_from(lambda n: n))
    y_other = run.readout(items, which, make_edit=patch_from(lambda n: {0: 1, 1: 3, 3: 0}[n]))
    print(f"unedited {[round(y0[n], 4) for n in which]}; self-patch {[round(y_self[n], 4) for n in which]}; "
          f"patched from another prompt {[round(y_other[n], 4) for n in which]}")
    assert all(abs(y_self[n] - y0[n]) < 1e-5 for n in which)
    assert all(abs(y_other[n] - y0[n]) > 1e-4 for n in which)

    def add(ns):         # replacing by another prompt's activation = adding the difference, at the last horizon token
        rows = [{"token_indices": idx(n)[-1:], "vec": (acts[{0: 1, 1: 3, 3: 0}[n]][layer, -1] - acts[n][layer, -1])} for n in ns]
        return {"edit": RowEdit("add"), "x": 1.0, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]), "rows": rows}

    def rep(ns):
        rows = [{"token_indices": idx(n)[-1:], "donor": acts[{0: 1, 1: 3, 3: 0}[n]][layer, -1:]} for n in ns]
        return {"edit": PatchEdit(), "x": 1.0, "layer": layer, "positions": at_prompt([r["token_indices"] for r in rows]), "rows": rows}

    ya, yr = run.readout(items, which, make_edit=add), run.readout(items, which, make_edit=rep)
    assert all(abs(ya[n] - yr[n]) < 1e-5 for n in which) and any(abs(yr[n] - y0[n]) > 1e-5 for n in which)

    # from_prompt_end: the last prompt token and the opening, nothing before
    seen = []
    v = torch.zeros(32)
    v[0] = 1.0
    style, n = "a)/b)", 0
    ids = torch.tensor([run.chat_ids(items[n]["text"]) + run.openings[style]])
    with torch.no_grad(), steering(lcm.model, LinearEdit(v.numpy(), 1.0), 0.5, layer, from_prompt_end,
                                   prompt_len=ids.shape[1] - 3, record=seen):
        lcm.model(input_ids=ids)
    edited = seen[0]["delta_norm"][0].nonzero()[:, 0].tolist()
    print(f"from_prompt_end edits positions {edited} of {ids.shape[1]} (opening of 3 tokens)")
    assert edited == list(range(ids.shape[1] - 4, ids.shape[1]))


def test_read_openings_on_a_real_tokenizer():
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3.5-2B tokenizer not cached")
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    items = [{"labels": ["a)", "b)"], "far_label": "a)"}] * 10 + [{"labels": ["1)", "2)"], "far_label": "2)"}] * 4
    replies = [{"generated_ids": enc(f"I choose: {'a' if k % 3 else 'b'}). My reasoning: it pays."),
                "choice": "far" if k % 3 else "near"} for k in range(10)]
    replies[4] = {"generated_ids": enc("Neither."), "choice": None}                        # unparsed: ignored
    replies += [{"generated_ids": enc("I choose: 2). My reasoning: it pays."), "choice": "far"}] * 4   # nobody chose 1)
    openings, label_ids = read_openings(tok, items, replies)
    shown = {s: ([tok.decode([i]) for i in ids], {lab: tok.decode([i]) for lab, i in label_ids[s].items()}) for s, ids in openings.items()}
    print(shown)
    for style in ("a)/b)", "1)/2)"):
        assert tok.decode(openings[style]).strip() == "I choose:"
        assert {lab: tok.decode([i]).strip() for lab, i in label_ids[style].items()} == {lab: lab[0] for lab in style.split("/")}
    # one reply in three opening differently: below the 0.9 share
    odd = [dict(r, generated_ids=enc("My pick, I choose: a). My reasoning: x.")) if k % 3 == 1 and k < 10 and r["choice"] else r
           for k, r in enumerate(replies)]
    with pytest.raises(ValueError):
        read_openings(tok, items, odd)
    read_openings(tok, items, odd, min_share=0.5)


def test_activations_without_an_opening_equal_the_readout_pass_capture(setup):
    lcm, run, items = setup
    _, acts = run.readout(items, [0, 1, 3], capture_of=lambda n: items[n]["token_indices"])
    got = run.activations([items[n]["text"] for n in (0, 1, 3)], [items[n]["token_indices"] for n in (0, 1, 3)], [1, 3])
    diff = max(float((got[i] - acts[n][[1, 3]]).abs().max()) for i, n in enumerate((0, 1, 3)))
    print(f"activations {tuple(got.shape)}; max |no-opening pass - readout pass capture| {diff:.2e}")
    assert got.shape == (3, 2, 3, 32) and diff < 1e-5
