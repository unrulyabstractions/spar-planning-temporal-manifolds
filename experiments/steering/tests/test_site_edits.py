"""The per-prompt edits at prompt tokens (steer.edits.PatchEdit, RowEdit) inside a tiny random Qwen3 on the CPU:
during generate() with left padding and the key-value cache, and against their definitions.

The checks that a GPU run repeats on the real model before it trusts its edits are the same ones:
a self-patch changes nothing; replacing by a vector equals adding the difference; replacing a subspace by the
prompt's own activation changes nothing.
"""

import pytest
import torch

from steer.edits import PatchEdit, RowEdit
from steer.hooks import at_prompt, steering
from steer.layers import capture
from test_layers import tiny_qwen3

LAYER = 2
NEW = 5
D = 32
PAD = 3                                                    # row 0 is left-padded by 3


@pytest.fixture(scope="module")
def tiny():
    model = tiny_qwen3()
    ids = torch.tensor([[0, 0, 0, 5, 9, 2, 7, 11], [3, 8, 1, 4, 6, 10, 12, 13]])
    donor_ids = torch.tensor([[0, 0, 0, 5, 14, 15, 7, 11], [3, 8, 16, 17, 18, 10, 12, 13]])   # other "horizon" tokens
    mask = (torch.arange(8)[None, :] >= torch.tensor([[PAD], [0]])).long()
    return model, ids, donor_ids, mask


def generate(model, ids, mask):
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=NEW, min_new_tokens=NEW,
                             do_sample=False, pad_token_id=0, output_scores=True, return_dict_in_generate=True)
    return torch.stack(out.scores)                         # [steps, batch, vocab]


def prompt_acts(model, ids, mask, layer=LAYER):
    """Residual stream of the prompt pass at `layer`: [batch, tokens, d] (padded positions included)."""
    with torch.no_grad(), capture(model, [layer]) as acts:
        model(input_ids=ids, attention_mask=mask)
    return acts[layer].clone()


def rows_from(acts, indices, key="donor"):
    """ctx.rows for a batch: row i's activations at its own token indices (unpadded), from `acts` (padded)."""
    pads = [PAD, 0]
    return [{"token_indices": idx, key: acts[i, [pads[i] + k for k in idx]]} for i, idx in enumerate(indices)]


def test_self_patch_changes_nothing(tiny):
    model, ids, _, mask = tiny
    own = prompt_acts(model, ids, mask)
    idx = [[1, 2], [2, 3, 4]]
    # Same kind of pass as the one the activations came from: donor - h is exactly 0, so the result is bit-identical.
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=mask).logits
        with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx), rows=rows_from(own, idx)):
            fwd = model(input_ids=ids, attention_mask=mask).logits
    # In generate() the prefill pass differs from a plain forward pass in the last bit of some activations (the
    # padded row here), so a self-patch from separately captured activations is exact only to rounding.
    base = generate(model, ids, mask)
    with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx), rows=rows_from(own, idx)):
        got = generate(model, ids, mask)
    print(f"self-patch at tokens {idx}: forward pass bit-identical: {torch.equal(fwd, ref)}; "
          f"in generate() max |score difference| {(got - base).abs().max().item():.3g}")
    assert torch.equal(fwd, ref)
    assert torch.allclose(got, base, atol=1e-6)


def test_patching_every_prompt_token_gives_the_donor_prompts_first_token(tiny):
    # Above the edited layer the prompt pass sees only this layer's residual stream, so replacing it at every prompt
    # token by the donor's must reproduce the donor prompt's scores for the first generated token, padding included.
    # Later tokens need not match: their own states below the edited layer attend to the recipient's unedited prompt.
    model, ids, donor_ids, mask = tiny
    base, donor_out = generate(model, ids, mask), generate(model, donor_ids, mask)
    donor = prompt_acts(model, donor_ids, mask)
    idx = [list(range(5)), list(range(8))]
    with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx), rows=rows_from(donor, idx)):
        got = generate(model, ids, mask)
    step = (got - donor_out).abs().amax((1, 2))
    print(f"all-token patch: first-token max |patched - donor prompt| {step[0].item():.3g} "
          f"(recipient - donor prompt {(base[0] - donor_out[0]).abs().max().item():.3g}); later steps {[round(v, 3) for v in step[1:].tolist()]}")
    assert (base[0] - donor_out[0]).abs().max() > 1e-2     # the two prompts do differ
    assert torch.allclose(got[0], donor_out[0], atol=1e-5)
    assert step[1:].max() > 1e-2                           # and the later tokens are neither prompt's


def test_a_patch_at_some_tokens_sets_exactly_those_activations(tiny):
    model, ids, donor_ids, mask = tiny
    own, donor = prompt_acts(model, ids, mask), prompt_acts(model, donor_ids, mask)
    idx = [[1, 2], []]                                     # row 1 is not edited
    record = []
    with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx), rows=rows_from(donor, idx), record=record):
        edited = prompt_acts(model, ids, mask)             # captured after the edit (hooks run in order)
        scores = generate(model, ids, mask)
    assert torch.allclose(edited[0, [PAD + 1, PAD + 2]], donor[0, [PAD + 1, PAD + 2]], atol=1e-6)
    keep = torch.ones(8, dtype=torch.bool)
    keep[[PAD + 1, PAD + 2]] = False
    assert torch.equal(edited[0, keep], own[0, keep]) and torch.equal(edited[1], own[1])
    assert torch.equal(scores[:, 1], generate(model, ids, mask)[:, 1])                  # row 1 untouched
    passes = [int(r["ctx"].mask.sum()) for r in record]
    print(f"edited positions per pass (one capture pass, then prefill and {NEW - 1} decode steps): {passes}")
    assert passes[0] == 2 and passes[1] == 2 and all(p == 0 for p in passes[2:])       # decode steps are never edited


def test_strength_is_the_share_of_the_way_and_can_differ_by_row(tiny):
    model, ids, donor_ids, mask = tiny
    own, donor = prompt_acts(model, ids, mask), prompt_acts(model, donor_ids, mask)
    idx = [[1, 2], [2, 3, 4]]
    rows = rows_from(donor, idx)
    with steering(model, PatchEdit(), torch.tensor([0.25, 0.0]), LAYER, at_prompt(idx), rows=rows):
        part = prompt_acts(model, ids, mask)
    want = own[0, [PAD + 1, PAD + 2]] + 0.25 * (donor[0, [PAD + 1, PAD + 2]] - own[0, [PAD + 1, PAD + 2]])
    print(f"x = 0.25 on row 0: max error {(part[0, [PAD + 1, PAD + 2]] - want).abs().max().item():.3g}; x = 0 on row 1 exact: {torch.equal(part[1], own[1])}")
    assert torch.allclose(part[0, [PAD + 1, PAD + 2]], want, atol=1e-6) and torch.equal(part[1], own[1])


def test_replacing_by_a_vector_equals_adding_the_difference(tiny):
    # The gate of the centroid edits: PatchEdit with a stored vector, and RowEdit("add") with (vector - own).
    model, ids, _, mask = tiny
    own = prompt_acts(model, ids, mask)
    last = [[4], [7]]                                      # one token per row
    v = torch.randn(2, D, generator=torch.Generator().manual_seed(0)) * own.norm(dim=-1).mean() / D ** 0.5
    rows_rep = [{"token_indices": last[i], "donor": v[i][None]} for i in range(2)]
    rows_add = [{"token_indices": last[i], "vec": v[i] - own[i, [PAD, 0][i] + last[i][0]]} for i in range(2)]
    base = generate(model, ids, mask)
    with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(last), rows=rows_rep):
        rep = generate(model, ids, mask)
    with steering(model, RowEdit("add"), 1.0, LAYER, at_prompt(last), rows=rows_add):
        add = generate(model, ids, mask)
    print(f"max |replace - add of the difference| {(rep - add).abs().max().item():.3g}; max |replace - unedited| {(rep - base).abs().max().item():.3g}")
    assert (rep - base).abs().max() > 1e-2 and torch.allclose(rep, add, atol=1e-4)


def test_subspace_replacement(tiny):
    model, ids, _, mask = tiny
    own = prompt_acts(model, ids, mask)
    last = [[4], [7]]
    own_last = torch.stack([own[0, PAD + 4], own[1, 7]])
    g = torch.Generator().manual_seed(1)
    Q = torch.linalg.qr(torch.randn(D, D, generator=g)).Q.T.contiguous()                # [d, d] orthonormal rows
    B4 = Q[:4]
    v = torch.randn(2, D, generator=g)
    base = generate(model, ids, mask)
    # replacing a subspace by the prompt's own activation changes nothing
    with steering(model, RowEdit("subspace", B4), 1.0, LAYER, at_prompt(last),
                  rows=[{"token_indices": last[i], "vec": own_last[i]} for i in range(2)]):
        same = generate(model, ids, mask)
    # only the coordinates in span(B) change, and they become the vector's
    rows = [{"token_indices": last[i], "vec": v[i]} for i in range(2)]
    with steering(model, RowEdit("subspace", B4), 1.0, LAYER, at_prompt(last), rows=rows):
        edited = prompt_acts(model, ids, mask)
    e_last = torch.stack([edited[0, PAD + 4], edited[1, 7]])
    in_span = ((e_last - v) @ B4.T).abs().max().item()
    off_span = ((e_last - own_last) @ Q[4:].T).abs().max().item()
    # with a basis of the whole space it is the patch
    with steering(model, RowEdit("subspace", Q), 1.0, LAYER, at_prompt(last), rows=rows):
        full = generate(model, ids, mask)
    with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(last),
                  rows=[{"token_indices": last[i], "donor": v[i][None]} for i in range(2)]):
        patch = generate(model, ids, mask)
    print(f"own-subspace replace: max |difference| {(same - base).abs().max().item():.3g}; in-span error {in_span:.3g}; "
          f"off-span change {off_span:.3g}; full basis against patch {(full - patch).abs().max().item():.3g}")
    assert torch.allclose(same, base, atol=1e-4)
    assert in_span < 1e-5 and off_span < 1e-5
    assert torch.allclose(full, patch, atol=1e-4)


def test_padding_does_not_change_an_edit(tiny):
    # Row 0 alone and unpadded must give what it gives inside the padded batch.
    model, ids, donor_ids, mask = tiny
    donor = prompt_acts(model, donor_ids, mask)
    idx = [[1, 2], [2, 3, 4]]
    with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx), rows=rows_from(donor, idx)):
        batch = generate(model, ids, mask)
    alone_ids, alone_mask = ids[:1, PAD:], mask[:1, PAD:]
    with steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx[:1]),
                  rows=[{"token_indices": idx[0], "donor": donor[0, [PAD + 1, PAD + 2]]}]):
        alone = generate(model, alone_ids, alone_mask)
    print(f"row 0 padded in a batch against alone: max |score difference| {(batch[:, 0] - alone[:, 0]).abs().max().item():.3g}")
    assert torch.allclose(batch[:, 0], alone[:, 0], atol=1e-4)


def test_misuse_is_refused(tiny):
    model, ids, _, mask = tiny
    own = prompt_acts(model, ids, mask)
    idx = [[1, 2], [2]]
    with pytest.raises(ValueError, match="rows"), steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx)):
        generate(model, ids, mask)                                                     # no rows given
    with pytest.raises(ValueError, match="rows for a batch"), \
            steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx), rows=rows_from(own, idx)[:1]):
        generate(model, ids, mask)
    bad = [{"token_indices": [1, 2], "donor": own[0, [PAD + 1]]}, {"token_indices": [2], "donor": own[1, [2]]}]
    with pytest.raises(ValueError, match="donor has shape"), steering(model, PatchEdit(), 1.0, LAYER, at_prompt(idx), rows=bad):
        generate(model, ids, mask)                                                     # one donor row for two tokens
    with pytest.raises(ValueError):
        RowEdit("subspace")
    with pytest.raises(ValueError):
        RowEdit("add", basis=torch.eye(D))
    with pytest.raises(ValueError):
        RowEdit("replace")
