"""How much an edit at a prompt token changes the model's predictions after that token, on the prompt itself.

For an edit that is meant to change the horizon, "the predictions changed" is not damage: rewriting the horizon in
the text changes them too. The reference is therefore the text rewrite to the same target, and the damage is how far
the edited model is from it (`kl_text`). Definitions as in main_experiment/DAMAGE_SPEC.md (branch
main-exp-analysis). All from three passes over the same prompt, each giving log-probabilities at the positions from
the edited token to the answer slot (Runner.logprobs_from):

    none   the unedited prompt
    text   the prompt with the target horizon written in the text
    edit   the unedited prompt under the edit

The last row of each is the answer slot (the position whose logits give the label); the rows before it are "after
the site": their next-token predictions are downstream of the edit, and the answer, the effect being scored, is
left out. The text rewrite may tokenize its horizon in more or fewer tokens; rows are aligned from the end, which is
valid when the tokens after the horizon are the same (`same_tail`).
"""

from __future__ import annotations

import torch

KEYS = ("kl_text", "kl_unedited", "kl_text_ref", "label_mass", "health")


def kl_mean(logp_ref: torch.Tensor, logp: torch.Tensor) -> float:
    """Mean over rows of KL(ref || q), from log-probabilities [rows, vocabulary]."""
    ref, q = logp_ref.float(), logp.float()
    return float((ref.exp() * (ref - q)).sum(-1).mean())


def same_tail(ids_a: list[int], ids_b: list[int]) -> bool:
    """Whether two prompts have the same tokens after their edited token (ids from the token after it to the end)."""
    return list(ids_a) == list(ids_b)


def scalars(logp_none: torch.Tensor, logp_text: torch.Tensor, logp_edit: torch.Tensor, label_ids) -> dict:
    """The stored numbers for one (prompt, arm, target). Each argument: [positions + 1, vocabulary], the edited
    token's position first and the answer slot last.

        kl_text      mean KL(text || edit) after the site: distance from the model that read the target in the text
        kl_unedited  mean KL(none || edit): the total change
        kl_text_ref  mean KL(none || text): what the rewrite itself changes
        label_mass   p(near label) + p(far label) at the answer slot, under the edit
        health       label_mass / the text rewrite's label mass
    """
    if not logp_none.shape == logp_text.shape == logp_edit.shape or len(logp_none) < 2:
        raise ValueError(f"rows do not line up: {tuple(logp_none.shape)}, {tuple(logp_text.shape)}, {tuple(logp_edit.shape)}")
    ids = list(label_ids)
    mass_edit = float(logp_edit[-1, ids].float().exp().sum())
    mass_text = float(logp_text[-1, ids].float().exp().sum())
    return {"kl_text": kl_mean(logp_text[:-1], logp_edit[:-1]), "kl_unedited": kl_mean(logp_none[:-1], logp_edit[:-1]),
            "kl_text_ref": kl_mean(logp_none[:-1], logp_text[:-1]), "label_mass": mass_edit,
            "health": mass_edit / mass_text if mass_text > 0 else float("nan")}
