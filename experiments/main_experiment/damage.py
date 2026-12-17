"""Damage measures on task prompts for replacement edits (DAMAGE_SPEC.md).

The model-side code (forward passes with and without the edit) belongs to the run's code path; this module only turns
logits into the stored scalars, matches a null's scale, and summarises damage.jsonl. Torch for the per-prompt part
(it runs where the logits are, on the GPU); numpy for the summary.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HEALTH_MIN = 0.95
MATCH_TOL = 0.10


def kl_rows(logp_ref, logp):
    """KL(ref || q) per row, from log-probabilities [T, V] (torch). Float32 for the sum."""
    ref, q = logp_ref.float(), logp.float()
    return (ref.exp() * (ref - q)).sum(-1)


def after_site(site: int, slot: int):
    """Positions whose next-token predictions are downstream of an edit at `site`, excluding the answer slot."""
    if not 0 <= site < slot:
        raise ValueError(f"site {site} must come before the answer slot {slot}")
    return list(range(site, slot))


def check_suffix(ids_a, ids_b, n: int) -> None:
    """The last n tokens must be identical, so that positions can be aligned from the end."""
    a, b = list(ids_a)[-n:], list(ids_b)[-n:]
    if a != b:
        raise ValueError("texts differ after the horizon span; positions cannot be aligned from the end")


def label_mass(logits_slot, label_ids) -> float:
    import torch
    p = torch.softmax(logits_slot.float(), -1)
    return float(p[list(label_ids)].sum())


def prompt_damage(logits_none, logits_text, logits_edit, site_none: int, site_text: int, slot_none: int,
                  slot_text: int, label_ids) -> dict:
    """Scalars for one (prompt, arm, target). logits_*: [T, V] for the unedited prompt, the text rewrite to the target,
    and the edited unedited-prompt (same tokens as `none`). The text rewrite may have a different length inside the
    horizon span; the positions after the site are aligned from the answer slot backwards."""
    import torch
    pos_n = after_site(site_none, slot_none)
    pos_t = after_site(site_text, slot_text)
    if len(pos_n) != len(pos_t):
        raise ValueError(f"{len(pos_n)} positions after the site in the prompt, {len(pos_t)} in the text rewrite")
    ln = torch.log_softmax(logits_none[pos_n].float(), -1)
    lt = torch.log_softmax(logits_text[pos_t].float(), -1)
    le = torch.log_softmax(logits_edit[pos_n].float(), -1)
    m_edit, m_text = label_mass(logits_edit[slot_none], label_ids), label_mass(logits_text[slot_text], label_ids)
    return {"kl_text": float(kl_rows(lt, le).mean()), "kl_unedited": float(kl_rows(ln, le).mean()),
            "kl_text_ref": float(kl_rows(ln, lt).mean()), "label_mass": m_edit,
            "health": m_edit / m_text if m_text > 0 else float("nan")}


def match_scale(f, target: float, c0: float = 1.0, tol: float = MATCH_TOL, max_steps: int = 30):
    """A scale c > 0 with f(c) within `tol` (relative) of `target`, for f increasing in c: bracket by doubling or
    halving from c0, then bisect on log c. Same algorithm as evaluation/replay_eval.py:match_strength.
    Returns (c, f(c), matched, steps)."""
    c, steps = c0, 0
    fc = f(c); steps += 1
    lo = hi = None
    while steps < max_steps:
        if abs(fc / target - 1) <= tol:
            return c, fc, True, steps
        if fc < target:
            lo = (c, fc)
            c = c * 2 if hi is None else float(np.sqrt(lo[0] * hi[0]))
        else:
            hi = (c, fc)
            c = c / 2 if lo is None else float(np.sqrt(lo[0] * hi[0]))
        fc = f(c); steps += 1
    return c, fc, abs(fc / target - 1) <= tol, steps


def summary(run_dir, exp: str, layer: int | None = None, keep=None) -> dict:
    """Per arm, from damage.jsonl: median and 90th percentile of kl_text in units of the median kl_text_ref, and the
    share of (prompt, target) with health below HEALTH_MIN. `keep`: optional prompt mask."""
    rows = [json.loads(l) for l in open(Path(run_dir) / "damage.jsonl") if l.strip()]
    by_arm: dict[str, dict[str, list]] = {}
    for r in rows:
        if r["exp"] != exp or (layer is not None and r["layer"] not in (layer, None)):
            continue
        d = by_arm.setdefault(r["arm"], {"kl_text": [], "kl_text_ref": [], "health": []})
        for k in d:
            v = np.array([np.nan if x is None else x for x in r[k]], float)
            d[k].append(v if keep is None else v[keep])
    out = {}
    for arm, d in by_arm.items():
        kt, ref, h = (np.concatenate(d[k]) for k in ("kl_text", "kl_text_ref", "health"))
        unit = float(np.nanmedian(ref)) or float("nan")
        # over the measured entries only: (nan < HEALTH_MIN) is False, so nanmean would count an unmeasured prompt
        # (null in damage.jsonl, e.g. one outside --damage N) as healthy
        h = h[np.isfinite(h)]
        out[arm] = {"kl_text_median": float(np.nanmedian(kt)) / unit, "kl_text_p90": float(np.nanquantile(kt, 0.9)) / unit,
                    "unhealthy_share": float((h < HEALTH_MIN).mean()) if len(h) else float("nan"),
                    "n": int(np.isfinite(kt).sum())}
    return out
