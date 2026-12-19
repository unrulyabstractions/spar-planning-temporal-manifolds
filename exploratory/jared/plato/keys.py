"""Chat-anchor keys (PlatoKeySpec.md §9) and how one is chosen without horizon data.

A candidate key is fit on the train chat-anchor prompts (inputs.is_train_chat) at one depth, from one subset of
positions, with one map:
  positions  all (4 word ends + tail + last), suffix (tail + last), words (the 4 word ends)
  map        rotation (Plato's Key: Procrustes + one scale), or linear (ridge regression, a general linear map; the
             penalty is RIDGE times the mean eigenvalue of the source anchors' covariance)
The choice, fixed before the run: highest top-1 retrieval on the held-out chat prompts. Each held-out source state,
mapped, must be closer (cosine, both centered on the recipient's anchor mean) to its own prompt's recipient state
than to every other held-out prompt's state at the same position. `criterion` names the positions scored:
"last" for readouts and edits at the answer slot (A3, B2-B4), "words" for the swap at a word inside the prompt (B1).
"""

import numpy as np
import torch

from plato.inputs import CHAT_POSITIONS, is_train_chat
from plato.rotation import fit_key

SUBSETS = {"all": (0, 1, 2, 3, 4, 5), "suffix": (4, 5), "words": (0, 1, 2, 3)}
CRITERIA = {"last": (5,), "words": (0, 1, 2, 3)}
RIDGE = (1e-3, 1e-2, 1e-1, 1.0)
assert CHAT_POSITIONS[4:] == ("tail", "last")


def chat_pairs(src, rec, frac, positions, train):
    """Paired states [n, d_A], [n, d_B] at chat-anchor depth `frac`, over the given position indices, for train or
    held-out prompts, where both tokenizers have the position (a missing one was stored as zeros)."""
    za, zb = src["chat"], rec["chat"]
    assert (za["ids"] == zb["ids"]).all()
    rows = np.array([is_train_chat(i) == train for i in za["ids"].astype(str)])
    li_a, li_b = list(za["fracs"]).index(frac), list(zb["fracs"]).index(frac)
    a = za["states"][rows, li_a][:, list(positions)]
    b = zb["states"][rows, li_b][:, list(positions)]
    ok = a.any(-1) & b.any(-1) & np.isfinite(a).all(-1) & np.isfinite(b).all(-1)   # inf: past float16's range
    return a[ok].astype(np.float32), b[ok].astype(np.float32)


def fit_linear(za, zb, ridge, device="cpu"):
    """Ridge map zb ~ mu_b + (za - mu_a) W, in the key format of plato.rotation (R = W, scale 1)."""
    a = torch.as_tensor(np.asarray(za), dtype=torch.float32, device=device)
    b = torch.as_tensor(np.asarray(zb), dtype=torch.float32, device=device)
    mu_a, mu_b = a.mean(0), b.mean(0)
    a, b = a - mu_a, b - mu_b
    gram = a.T @ a
    penalty = ridge * torch.trace(gram) / gram.shape[0]
    w = torch.linalg.solve(gram + penalty * torch.eye(gram.shape[0], device=device), a.T @ b)
    key = {"mu_a": mu_a, "mu_b": mu_b, "R": w, "scale": torch.ones((), device=device)}
    return {k: v.double().cpu().numpy() for k, v in key.items()}


def fit(candidate, za, zb, device="cpu"):
    if candidate["map"] == "rotation":
        return fit_key(za, zb, device)
    return fit_linear(za, zb, candidate["ridge"], device)


def retrieval(key, za, zb, device="cpu"):
    """Top-1 retrieval accuracy of mapped za rows among zb rows (row i is the match of row i)."""
    mu_b = torch.as_tensor(key["mu_b"], dtype=torch.float32, device=device)
    mu_a = torch.as_tensor(key["mu_a"], dtype=torch.float32, device=device)
    rotation = torch.as_tensor(key["R"], dtype=torch.float32, device=device)
    mapped = float(key["scale"]) * (torch.as_tensor(za, device=device) - mu_a) @ rotation
    target = torch.as_tensor(zb, device=device) - mu_b
    sims = torch.nn.functional.normalize(mapped, dim=1) @ torch.nn.functional.normalize(target, dim=1).T
    return float((sims.argmax(1) == torch.arange(len(za), device=device)).float().mean())


def candidates():
    for subset in SUBSETS:
        yield {"positions": subset, "map": "rotation"}
        for ridge in RIDGE:
            yield {"positions": subset, "map": "linear", "ridge": ridge}


def choose(src, rec, frac, criterion, device="cpu"):
    """Fit every candidate at `frac` on the train prompts; score each on the held-out prompts at the criterion's
    positions. Returns the best candidate with its key and the whole table."""
    test_a, test_b = chat_pairs(src, rec, frac, CRITERIA[criterion], train=False)
    table, best = [], None
    for cand in candidates():
        za, zb = chat_pairs(src, rec, frac, SUBSETS[cand["positions"]], train=True)
        key = fit(cand, za, zb, device)
        row = {**cand, "n_train": len(za), "n_test": len(test_a), "retrieval": retrieval(key, test_a, test_b, device)}
        table.append(row)
        if best is None or row["retrieval"] > best[0]["retrieval"]:
            best = (row, key)
    return {"choice": best[0], "key": best[1], "table": table, "frac": frac, "criterion": criterion}
