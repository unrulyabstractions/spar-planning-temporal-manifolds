"""Forward passes with edits for SPEC.md §4: residual edits at the input of a decoder layer, head-output patches,
the far-minus-near label logit, hidden-state capture, per-head direct logit attribution and attention capture.

Layer L means hidden_states[L], the input of decoder layer L, as in the curve bundles.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class ResidualEdit:
    """At decoder-layer input `layer`, position `pos`: h <- h + P (target - h), where P projects on the columns of
    `basis` [d, k] (mode "in"), on its orthogonal complement (mode "out"), or is the identity (basis None).
    `add` (if given) is added after that, for the noise floor."""
    layer: int
    pos: int
    target: np.ndarray | None = None
    basis: np.ndarray | None = None
    mode: str = "in"
    add: np.ndarray | None = None


@dataclass
class HeadPatch:
    """At layer `layer`'s o_proj input, heads `heads`, positions `positions`: write the source's values."""
    layer: int
    heads: list[int]
    positions: list[int]
    source: torch.Tensor        # [seq, n_heads * head_dim] o_proj input of the source prompt at this layer


@dataclass
class Row:
    ids: list[int]
    read_pos: int
    near_id: int
    far_id: int
    edits: list = field(default_factory=list)


def apply_residual_edit(h: torch.Tensor, e: ResidualEdit) -> torch.Tensor:
    """The edited vector for one position (h: [d]); float64 arithmetic, cast back."""
    x = h.double()
    out = x
    if e.target is not None:
        delta = torch.as_tensor(e.target, dtype=torch.float64, device=h.device) - x
        if e.basis is None:
            out = x + delta
        else:
            U = torch.as_tensor(e.basis, dtype=torch.float64, device=h.device)
            proj = U @ (U.T @ delta)
            out = x + (proj if e.mode == "in" else delta - proj)
    if e.add is not None:
        out = out + torch.as_tensor(e.add, dtype=torch.float64, device=h.device)
    return out.to(h.dtype)


class Engine:
    def __init__(self, model, tok=None):
        self.model = model
        self.tok = tok
        self.layers = model.model.layers
        cfg = model.config
        self.n_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.device = next(model.parameters()).device

    # ---- hooks ----

    @contextmanager
    def _hooks(self, rows: list[Row], capture_layers=(), capture_o_proj=False, dla=False, attn_layers=()):
        handles, store = [], {"hidden": {}, "o_proj": {}, "attn": {}}
        by_layer = {}
        for b, row in enumerate(rows):
            for e in row.edits:
                by_layer.setdefault(("res" if isinstance(e, ResidualEdit) else "head", e.layer), []).append((b, e))

        for (kind, L), items in by_layer.items():
            if kind == "res":
                def pre(module, args, kwargs, items=items):
                    h = args[0] if args else kwargs["hidden_states"]
                    h = h.clone()
                    for b, e in items:
                        h[b, e.pos] = apply_residual_edit(h[b, e.pos], e)
                    if args:
                        return (h,) + tuple(args[1:]), kwargs
                    kwargs["hidden_states"] = h
                    return args, kwargs
                handles.append(self.layers[L].register_forward_pre_hook(pre, with_kwargs=True))
            else:
                def pre_o(module, args, items=items):
                    x = args[0].clone()
                    for b, e in items:
                        for hd in e.heads:
                            sl = slice(hd * self.head_dim, (hd + 1) * self.head_dim)
                            x[b, e.positions, sl] = e.source[e.positions, sl].to(x.dtype)
                    return (x,) + tuple(args[1:])
                handles.append(self.layers[L].self_attn.o_proj.register_forward_pre_hook(pre_o))

        for L in capture_layers:
            def cap(module, args, kwargs, L=L):
                h = args[0] if args else kwargs["hidden_states"]
                store["hidden"][L] = h.detach()
            handles.append(self.layers[L].register_forward_pre_hook(cap, with_kwargs=True))
        if capture_o_proj or dla:
            for L, layer in enumerate(self.layers):
                def cap_o(module, args, L=L):
                    store["o_proj"][L] = args[0].detach()
                handles.append(layer.self_attn.o_proj.register_forward_pre_hook(cap_o))
        if dla:
            def cap_final(module, args):
                store["final"] = args[0].detach()
            handles.append(self.model.model.norm.register_forward_pre_hook(cap_final))
        for L in attn_layers:
            def cap_a(module, args, output, L=L):
                if output[1] is None:
                    raise RuntimeError("attention weights not returned: load the model with attn_implementation='eager'")
                store["attn"][L] = output[1].detach()
            handles.append(self.layers[L].self_attn.register_forward_hook(cap_a))
        try:
            yield store
        finally:
            for hd in handles:
                hd.remove()

    # ---- forward ----

    @torch.no_grad()
    def run(self, rows: list[Row], capture_layers=(), capture_o_proj=False, dla=False, attn_layers=(),
            capture_positions=None) -> dict:
        """One right-padded batch. Returns y = logit(far) - logit(near) and the two labels' probability mass at each
        row's read position; optionally hidden states at `capture_positions` [per row: list of positions] for each
        capture layer, the full o_proj inputs (source caches for head patches), per-head direct logit attribution
        to y at the read position, and attention rows of the read position."""
        n = max(len(r.ids) for r in rows)
        pad = self.model.config.pad_token_id or 0
        ids = torch.full((len(rows), n), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for b, r in enumerate(rows):
            ids[b, :len(r.ids)] = torch.tensor(r.ids)
            mask[b, :len(r.ids)] = 1
        with self._hooks(rows, capture_layers, capture_o_proj, dla, attn_layers) as store:
            out = self.model.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device))
        last = out.last_hidden_state                       # after the final norm
        read = torch.tensor([r.read_pos for r in rows], device=self.device)
        bidx = torch.arange(len(rows), device=self.device)
        h_read = last[bidx, read].float()
        W = self.model.lm_head.weight
        near = torch.tensor([r.near_id for r in rows], device=self.device)
        far = torch.tensor([r.far_id for r in rows], device=self.device)
        logits = h_read @ W.float().T
        lse = torch.logsumexp(logits, dim=-1)
        l_near, l_far = logits[bidx, near], logits[bidx, far]
        res = {"y": (l_far - l_near).cpu().numpy(),
               "mass": (torch.exp(l_near - lse) + torch.exp(l_far - lse)).cpu().numpy()}
        if capture_layers:
            res["hidden"] = {L: [store["hidden"][L][b, capture_positions[b]].float().cpu().numpy()
                                 for b in range(len(rows))] for L in capture_layers}
        if capture_o_proj:
            res["o_proj"] = [{L: store["o_proj"][L][b].clone() for L in store["o_proj"]} for b in range(len(rows))]
        if dla:
            res["dla"] = self._dla(store, rows, read, near, far)
        if attn_layers:
            res["attn"] = {L: torch.stack([store["attn"][L][b, :, read[b], :len(rows[b].ids)]
                                           for b in range(len(rows))]).float().cpu().numpy()
                           if len({len(r.ids) for r in rows}) == 1 else
                           [store["attn"][L][b, :, read[b], :len(rows[b].ids)].float().cpu().numpy()
                            for b in range(len(rows))] for L in attn_layers}
        return res

    def _dla(self, store, rows, read, near, far) -> np.ndarray:
        """Each head's write w at the read position, through the final RMS norm with its scale frozen at this run's
        residual (normed = gamma * x / rms(x), so w adds gamma * w / rms(x)), dotted with the far-minus-near
        unembedding: [batch, layers, heads]."""
        norm = self.model.model.norm
        bidx = torch.arange(len(rows), device=self.device)
        x_final = store["final"]
        rms = torch.sqrt(x_final[bidx, read].float().pow(2).mean(-1) + norm.variance_epsilon)       # [B]
        u = (self.model.lm_head.weight[far].float() - self.model.lm_head.weight[near].float()) * norm.weight.float()
        out_arr = np.zeros((len(rows), len(self.layers), self.n_heads), dtype=np.float32)
        for L, layer in enumerate(self.layers):
            z = store["o_proj"][L][bidx, read].float()                                                 # [B, H*dh]
            Wo = layer.self_attn.o_proj.weight.float()                                                 # [d, H*dh]
            for hd in range(self.n_heads):
                sl = slice(hd * self.head_dim, (hd + 1) * self.head_dim)
                w = z[:, sl] @ Wo[:, sl].T                                                             # [B, d]
                out_arr[:, L, hd] = ((w * u).sum(-1) / rms).cpu().numpy()
        return out_arr


def load(model_name: str, device="cuda", dtype=torch.bfloat16, eager=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=device,
                                                 attn_implementation="eager" if eager else "sdpa")
    model.eval()
    return Engine(model, tok)
