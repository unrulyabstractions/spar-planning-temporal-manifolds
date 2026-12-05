"""The steering edits as torch functions of the residual stream, for use inside the model (steer/hooks.py).

An edit maps activations h [batch, tokens, d] and a request x to a displacement delta(h, x, ctx) of the same shape;
the edited stream is h + delta. Edits compute delta at every position, and the hook decides which positions receive
it (prompt, generated, never padding). So an edit never needs to know where it is applied, and a random control can be
matched to an edit's size token by token from delta itself.

    edit = LinearEdit(direction, typical_norm)     kind "push":   x = strength, a fraction of the typical norm
    edit = CurveEdit(manifold, mode="snap")        kind "target": x = shift along the curve, decades of log10(days)

    edit = PatchEdit()                             kind "patch":  x = share of the way to the supplied activations
    edit = RowEdit("add")                          kind "row":    x = multiple of the supplied vector
    edit = RowEdit("subspace", basis)

x is a number, or a tensor [batch] with one value per row. LinearEdit and CurveEdit ignore ctx. PatchEdit and RowEdit
are per-prompt edits at chosen prompt tokens: they read each row's token indices and tensors from ctx.rows (pass
`rows=` to steer.hooks.steering, with positions=at_prompt(the same token indices)). A donor patch, a centroid
replacement and a centroid displacement (steer/centroids.py) are all one of these two with different tensors.

These are the torch counterparts of the numpy references `steer.directions.steer_linear` and `Manifold.steer`;
tests/test_edits.py checks that they agree. Arithmetic is done in `dtype` (float32 by default; float64 in tests).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from steer.manifold import STEER_MODES, Manifold

ROLE_PAD, ROLE_PROMPT, ROLE_GENERATED = 0, 1, 2


@dataclass
class EditContext:
    """What a hook knows about the tokens of one forward pass.

    role:     [batch, tokens] int, ROLE_PAD / ROLE_PROMPT / ROLE_GENERATED
    position: [batch, tokens] int, index of the token in its row's sequence (left padding included)
    mask:     [batch, tokens] bool, the positions this pass edits
    rows:     per-row facts supplied by the caller (e.g. uid, stated horizon in log10 days, option order), or None
    """
    role: torch.Tensor
    position: torch.Tensor
    mask: torch.Tensor
    rows: Optional[list[dict]] = None


def _per_row(x, batch: int, device, dtype) -> torch.Tensor:
    """x as a [batch, 1, 1] tensor: a number for every row, or one value per row."""
    x = torch.as_tensor(x, dtype=dtype, device=device)
    if x.ndim == 0:
        x = x.expand(batch)
    if x.shape != (batch,):
        raise ValueError(f"x must be a number or have shape ({batch},), not {tuple(x.shape)}")
    return x[:, None, None]


class _Tensors:
    """numpy arrays of an edit, converted once per (device, dtype)."""

    def __init__(self, **arrays: np.ndarray):
        self._arrays = arrays
        self._cache: dict = {}

    def get(self, device, dtype) -> dict:
        key = (str(device), dtype)
        if key not in self._cache:
            self._cache[key] = {k: torch.as_tensor(np.asarray(v), dtype=dtype, device=device)
                                for k, v in self._arrays.items()}
        return self._cache[key]


@dataclass
class LinearEdit:
    """h + x * typical_norm * direction (CAA, the reward control, a random control: any fixed direction)."""
    direction: np.ndarray            # [d] unit vector
    typical_norm: float
    dtype: torch.dtype = torch.float32
    kind: str = field(default="push", init=False)

    def __post_init__(self):
        self._t = _Tensors(direction=self.direction)

    def delta(self, h: torch.Tensor, x, ctx: Optional[EditContext] = None) -> torch.Tensor:
        u = self._t.get(h.device, self.dtype)["direction"]
        return _per_row(x, h.shape[0], h.device, self.dtype) * self.typical_norm * u.expand(*h.shape)

    def __call__(self, h, x, ctx=None):
        return h.to(self.dtype) + self.delta(h, x, ctx)


@dataclass
class CurveEdit:
    """Slide along the manifold curve by x decades (Manifold.steer's two modes; see steer/manifold.py).

    t-hat is read per token: the log-time of the polyline vertex nearest to the token's subspace coordinates.
      snap:     the subspace part becomes the curve point at t-hat + x
      displace: adds c(t-hat + x) - c(t-hat)
    Both clamp t-hat + x to the curve's range and leave the part orthogonal to the subspace unchanged.
    """
    manifold: Manifold
    mode: str
    dtype: torch.dtype = torch.float32
    chunk: int = 4096                # tokens per nearest-vertex search (bounds the [tokens, grid] distance matrix)
    kind: str = field(default="target", init=False)

    def __post_init__(self):
        if self.mode not in STEER_MODES:
            raise ValueError(f"mode must be one of {STEER_MODES}")
        m = self.manifold
        self._t = _Tensors(mu=m.mu, U=m.U, t_grid=m.t_grid, curve=m.curve)

    def _nearest(self, z: torch.Tensor, curve: torch.Tensor) -> torch.Tensor:
        flat = z.reshape(-1, z.shape[-1])
        c2 = (curve * curve).sum(1)
        idx = torch.cat([((q * q).sum(1, keepdim=True) - 2 * q @ curve.T + c2[None, :]).argmin(1)
                         for q in flat.split(self.chunk)])
        return idx.reshape(z.shape[:-1])

    @staticmethod
    def _point(t: torch.Tensor, t_grid: torch.Tensor, curve: torch.Tensor) -> torch.Tensor:
        """Curve coordinates at log-times t (any shape), clamped to the range, linear between vertices. At a vertex
        the result is that vertex exactly (the interpolation weight is exactly 0 there)."""
        t = t.clamp(t_grid[0], t_grid[-1])
        i = (torch.searchsorted(t_grid, t.contiguous(), right=True) - 1).clamp(0, len(t_grid) - 2)
        frac = ((t - t_grid[i]) / (t_grid[i + 1] - t_grid[i]))[..., None]
        return curve[i] * (1 - frac) + curve[i + 1] * frac

    def t_hat(self, h: torch.Tensor) -> torch.Tensor:
        p = self._t.get(h.device, self.dtype)
        z = (h.to(self.dtype) - p["mu"]) @ p["U"]
        return p["t_grid"][self._nearest(z, p["curve"])]

    def delta(self, h: torch.Tensor, x, ctx: Optional[EditContext] = None) -> torch.Tensor:
        p = self._t.get(h.device, self.dtype)
        z = (h.to(self.dtype) - p["mu"]) @ p["U"]                          # [batch, tokens, k]
        t_hat = p["t_grid"][self._nearest(z, p["curve"])]                 # [batch, tokens]
        shift = _per_row(x, h.shape[0], h.device, self.dtype)[..., 0]     # [batch, 1]
        target = self._point(t_hat + shift, p["t_grid"], p["curve"])
        start = z if self.mode == "snap" else self._point(t_hat, p["t_grid"], p["curve"])
        return (target - start) @ p["U"].T

    def __call__(self, h, x, ctx=None):
        return h.to(self.dtype) + self.delta(h, x, ctx)


def _prompt_pads(ctx: EditContext) -> Optional[list[int]]:
    """Left padding per row, or None if this pass does not hold the prompt (a decode step: nothing to edit)."""
    if ctx.rows is None:
        raise ValueError("this edit needs per-row facts: pass rows= to steering()")
    if len(ctx.rows) != ctx.role.shape[0]:
        raise ValueError(f"{len(ctx.rows)} rows for a batch of {ctx.role.shape[0]}")
    if int(ctx.position[0, 0]) != 0:
        return None
    return (ctx.role == ROLE_PAD).sum(1).tolist()


class PatchEdit:
    """Replace the residual stream at chosen prompt tokens by supplied activations: delta = x * (donor - h) there,
    0 elsewhere.

    ctx.rows[i] = {"token_indices": [...], "donor": tensor [len(token_indices), d]} for the layer being edited;
    token indices count the row's own model input, without padding (as steer.hooks.at_prompt). x = 1 is the full
    patch. "donor" may be another prompt's activations at the same tokens (a donor patch), or any stored vector,
    e.g. a centroid (steer/centroids.py). Use with positions=at_prompt(token_indices), which edits the same tokens.
    """
    kind = "patch"

    def __init__(self, dtype: torch.dtype = torch.float32):
        self.dtype = dtype

    def delta(self, h: torch.Tensor, x, ctx: EditContext) -> torch.Tensor:
        out = torch.zeros(h.shape, dtype=self.dtype, device=h.device)
        pads = _prompt_pads(ctx)
        if pads is None:
            return out
        scale = _per_row(x, h.shape[0], h.device, self.dtype)[:, 0, 0]
        for i, row in enumerate(ctx.rows):
            if row["token_indices"]:
                pos = [pads[i] + k for k in row["token_indices"]]
                donor = row["donor"].to(h.device, self.dtype)
                if donor.shape != (len(pos), h.shape[-1]):
                    raise ValueError(f"row {i}: donor has shape {tuple(donor.shape)}, expected {(len(pos), h.shape[-1])}")
                out[i, pos] = scale[i] * (donor - h[i, pos].to(self.dtype))
        return out

    def __call__(self, h, x, ctx):
        return h.to(self.dtype) + self.delta(h, x, ctx)


class RowEdit:
    """A per-prompt vector at chosen prompt tokens. ctx.rows[i] = {"token_indices": [...], "vec": tensor [d]}.

    mode "add":      delta = x * vec at each of the row's tokens
    mode "subspace": delta = x * (vec - h) B^T B, with B [k, d] orthonormal rows: the coordinates of h in span(B)
                     are replaced by vec's; the part of h orthogonal to B is kept. With B spanning the whole space
                     this is PatchEdit with the same vector at every token.
    """
    kind = "row"
    MODES = ("add", "subspace")

    def __init__(self, mode: str, basis: Optional[torch.Tensor] = None, dtype: torch.dtype = torch.float32):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        if (mode == "subspace") != (basis is not None):
            raise ValueError('a basis is required for mode "subspace" and not accepted for mode "add"')
        self.mode, self.basis, self.dtype = mode, basis, dtype

    def delta(self, h: torch.Tensor, x, ctx: EditContext) -> torch.Tensor:
        out = torch.zeros(h.shape, dtype=self.dtype, device=h.device)
        pads = _prompt_pads(ctx)
        if pads is None:
            return out
        scale = _per_row(x, h.shape[0], h.device, self.dtype)[:, 0, 0]
        B = None if self.basis is None else self.basis.to(h.device, self.dtype)
        for i, row in enumerate(ctx.rows):
            if not row["token_indices"]:
                continue
            pos = [pads[i] + k for k in row["token_indices"]]
            v = row["vec"].to(h.device, self.dtype)
            if self.mode == "add":
                out[i, pos] = scale[i] * v
            else:
                out[i, pos] = scale[i] * ((v - h[i, pos].to(self.dtype)) @ B.T) @ B
        return out

    def __call__(self, h, x, ctx):
        return h.to(self.dtype) + self.delta(h, x, ctx)
