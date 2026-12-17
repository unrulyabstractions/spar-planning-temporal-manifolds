"""Activation patching at the horizon: how far an edit at the horizon's tokens could move the answer.

The source of a patch is the same prompt with its horizon scaled by 10^(±Δ) in the same unit ("7 years" -> "70
years" at +1 decade, "0.7 years" at -1). Its states at layer L are put into the target prompt's replay, where the
target's own reasoning is kept (teacher forcing), so the readout is replay_eval's y = logit(far) - logit(near):

  text     no hook: the target's prompt with the source's horizon text, and the target's reasoning. The most a change
           of the stated horizon can do while the reasoning is held fixed.
  full     h <- h_src at the patched positions (every dimension): the ceiling for any edit of those tokens at layer L.
  subspace h <- h + P (h_src - h), P the orthogonal projection onto a basis (a fitted direction, a curve's PCs, or
           random directions for the null): how much of `full` that subspace carries.

Like the steering arms, each runs at +x (source 10^Δ times longer) and -x (10^Δ times shorter), so analyze.py's odd /
even / meaning / letter split and the switch-point shift apply unchanged. The reasoning stays the target's, so even a
perfect horizon edit does not move the switch point by Δ decades: patch:text measures what a real horizon change does
with the reasoning held fixed (2026-11-28, Qwen3-8B: meaning +0.52 logits, switch point unchanged).

Which positions (the replay's write span):
  horizon       the last token of the horizon phrase (the unit, " years"). Only that token can be aligned: numbers are
                one token per digit, so "7 years" and "70 years" have different lengths. It is also the first token
                whose state has read the whole phrase.
  from_horizon  that token through the end of the prompt. The text after the horizon is the same in source and target,
                so the positions align from the end. Reasoning tokens are never patched: the source has no reasoning.
A source state depends only on the tokens before it (causal attention), so the source needs one forward pass over its
prompt, not a generation.
"""

from __future__ import annotations

import zlib
from decimal import Decimal

import numpy as np
import torch

from steer.sites import horizon_char_span, locate_horizon

PATCH_SPANS = {"horizon": "horizon_last", "from_horizon": "from_horizon_last"}   # replay write span -> patched tokens


# ------------------------------------------------------------------ the source prompt

def scaled_horizon(horizon: str, decades: int) -> str:
    """The horizon with its number times 10^decades, in the same unit: ("7 years", 1) -> "70 years",
    ("10.32 years", -1) -> "1.032 years". Exact decimal arithmetic, so no float rounding enters the text."""
    number, unit = horizon.split(" ", 1)
    value = Decimal(number).scaleb(decades)
    return f"{value.normalize():f} {unit}"


UNITS = ["second", "minute", "hour", "day", "week", "month", "year", "decade", "century"]
PLURAL = {**{u: u + "s" for u in UNITS}, "century": "centuries"}
SINGULAR = {**{p: u for u, p in PLURAL.items()}, **{u: u for u in UNITS}}     # unit word -> its singular


def unit_stepped_horizon(horizon: str, steps: int) -> str:
    """The horizon with the same number in the unit `steps` rungs along UNITS, singular or plural as it was:
    ("7 years", 1) -> "7 decades", ("7 years", -1) -> "7 months", ("1 week", -1) -> "1 day". Each unit is one token
    for Qwen3, so unlike scaled_horizon the source has the target's token count and every token of the phrase lines
    up; only the unit token differs. The factor depends on the rung (years -> decades x10, -> months /12)."""
    number, unit = horizon.split(" ", 1)
    if unit not in SINGULAR:
        raise ValueError(f"{horizon!r}: the unit is not one of {UNITS}")
    i = UNITS.index(SINGULAR[unit]) + steps
    if not 0 <= i < len(UNITS):
        raise ValueError(f"{horizon!r}: no unit {steps:+d} rungs away")
    return f"{number} {UNITS[i] if unit in UNITS else PLURAL[UNITS[i]]}"


NEWBORN = "until your newborn child "
# Horizons stated without a number, each ladder ordered short to long (SPEC_think_steer4.md): implied by a life
# event (rough durations in jared/autoresearch/scratch/implied.py), and vague.
PHRASE_LADDERS = [
    [NEWBORN + event for event in ("starts crawling", "learns to walk", "starts preschool", "starts kindergarten",
                                   "starts high school", "graduates from college", "has children of their own",
                                   "retires", "has grown-up grandchildren")],
    ["the very short term", "the short term", "the long term", "the very long term"],
]


def ladder_stepped_horizon(horizon: str, steps: int) -> str:
    """The phrase `steps` rungs along the PHRASE_LADDERS ladder that holds `horizon`:
    ("the short term", 1) -> "the long term". Unlike unit_stepped_horizon the phrases differ in length, so only a
    span of the last token (horizon_last) lines up between source and target."""
    for ladder in PHRASE_LADDERS:
        if horizon in ladder:
            i = ladder.index(horizon) + steps
            if not 0 <= i < len(ladder):
                raise ValueError(f"{horizon!r}: no phrase {steps:+d} rungs away")
            return ladder[i]
    raise ValueError(f"{horizon!r} is on no phrase ladder")


SOURCES = {"scale": scaled_horizon, "unit": unit_stepped_horizon, "ladder": ladder_stepped_horizon}

YEARS_PER_UNIT = {"second": 1 / 31_557_600, "minute": 1 / 525_960, "hour": 1 / 8_766, "day": 1 / 365.25,
                  "week": 7 / 365.25, "month": 1 / 12, "year": 1.0, "decade": 10.0, "century": 100.0}


def split_horizon(horizon: str) -> tuple[float, str]:
    """("7.5 decades") -> (7.5, "decade"): the number and the singular unit of a numeric horizon."""
    number, unit = horizon.split(" ", 1)
    if unit not in SINGULAR:
        raise ValueError(f"{horizon!r}: the unit is not one of {UNITS}")
    return float(number), SINGULAR[unit]


def horizon_years(horizon: str) -> float:
    """A numeric horizon in years (Julian years: "365.25 days" is one year)."""
    number, unit = split_horizon(horizon)
    return number * YEARS_PER_UNIT[unit]


def whole_steps(x: float) -> int:
    """x as a whole number of steps (the text and source-free arms move the horizon by whole rungs)."""
    steps = int(round(x))
    if steps != x:
        raise ValueError(f"this arm moves the horizon by whole steps, not {x}")
    return steps


def source_horizon(horizon: str, steps: int, source: str = "scale") -> str:
    """The source prompt's horizon `steps` steps from the target's: decades of the number ("scale") or rungs of the
    unit ("unit"). steps = 0 is the target's own horizon."""
    return SOURCES[source](horizon, steps)


def with_horizon(text: str, horizon: str, new: str) -> str:
    """The prompt with the CONSTRAINT line's horizon replaced (an option can state the same duration; it is kept)."""
    start, end = horizon_char_span(text, horizon)
    return text[:start] + new + text[end:]


def span_indices(span: str, site, prompt_len: int) -> list[int]:
    """Token indices (into the model input) of a write span for one prompt with horizon site `site`
    (steer.sites.HorizonSite). Steering spans: horizon (the phrase), from_horizon (the phrase through the prompt's
    last token). Patch spans (PATCH_SPANS): the phrase's last token, or it through the prompt's last token."""
    first, last = site.token_indices[0], site.token_indices[-1]
    return {"horizon": list(site.token_indices),
            "from_horizon": list(range(first, prompt_len)),
            "horizon_last": [last],
            "from_horizon_last": list(range(last, prompt_len))}[span]


def find_horizon(tok, chat: str, text: str, horizon: str):
    """locate_horizon, with extract_horizon.py's audit: the tokens found must spell the horizon exactly."""
    site = locate_horizon(tok, chat, text, horizon)
    if site.decoded.strip() != horizon:
        raise ValueError(f"the horizon's tokens decode to {site.decoded!r}, not {horizon!r}")
    return site


def options_end(tok, chat: str, text: str, labels) -> int:
    """Index (into the model input `chat`) of the first token after the option lines: the start of the line after the
    last line of `text` that begins with an option label ("a)", "1)"). The steering spans after_options[_on] start
    here, so the options' delays are never edited."""
    if chat.count(text) != 1:
        raise ValueError(f"the prompt text appears {chat.count(text)} times in the model input, not once")
    starts, offset = [], 0
    for line in text.split("\n"):
        starts.append((offset, line))
        offset += len(line) + 1
    option_lines = [k for k, (_, line) in enumerate(starts) if any(line.startswith(lab) for lab in labels)]
    if len(option_lines) != len(labels) or option_lines[-1] + 1 >= len(starts):
        raise ValueError(f"expected {len(labels)} option lines followed by more text, found lines {option_lines}")
    boundary = chat.index(text) + starts[option_lines[-1] + 1][0]
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    return next(k for k, (a, _) in enumerate(enc["offset_mapping"]) if a >= boundary)


def token_mask(indices: list[list[int]]):
    """A steering `positions` callable for one right-padded teacher-forced pass: row i's tokens indices[i]. With right
    padding and one pass from position 0, a token's position is its index in the row's sequence."""

    def mask(ctx) -> torch.Tensor:
        if ctx.position.shape[0] != len(indices):
            raise ValueError(f"token_mask: {len(indices)} index lists for a batch of {ctx.position.shape[0]}")
        out = torch.zeros_like(ctx.position, dtype=torch.bool)
        for i, row in enumerate(indices):
            out[i, row] = True
        return out

    return mask


# ------------------------------------------------------------------ bases

def orthonormal_rows(V: np.ndarray) -> np.ndarray:
    """[k, d] orthonormal rows spanning the rows of V (k <= d)."""
    V = np.atleast_2d(np.asarray(V, dtype=np.float64))
    return np.linalg.qr(V.T)[0].T


def method_basis(method) -> np.ndarray:
    """The subspace a fitted method acts in: a linear method's direction (k = 1), a curve method's PCs (k components)."""
    if method.kind == "push":
        return orthonormal_rows(method.edit.direction)
    U = np.load(method.path / "arrays.npz")["U"]
    return orthonormal_rows(U if U.shape[0] < U.shape[1] else U.T)


def top_pc_basis(X: np.ndarray, k: int) -> np.ndarray:
    """[k, d] orthonormal rows: the top k principal components of the activations X [m, d] (the control for a curve's
    k PCs: the directions of largest variance, not of the horizon)."""
    Vt = np.linalg.svd(np.asarray(X, dtype=np.float64) - np.mean(X, axis=0), full_matrices=False)[2]
    return orthonormal_rows(Vt[:k])


def delta_svd(deltas: np.ndarray, keep: int) -> tuple[np.ndarray, np.ndarray]:
    """The top `keep` right singular vectors [keep, d] (orthonormal rows, strongest first) and all singular values of
    a patch's own changes, deltas [n, d] = source - target states. Not centred: the mean change is part of what the
    patch writes, so it belongs in the basis (a centred PCA would drop it)."""
    _, S, Vt = np.linalg.svd(np.asarray(deltas, dtype=np.float64), full_matrices=False)
    return Vt[:keep], S


def draw_basis(draws: np.ndarray, k: int, i: int) -> np.ndarray:
    """Null basis i of dimension k from a family of shared random unit vectors [n, d]: rows i*k .. i*k+k-1,
    orthonormalized (k = 1: draw i itself)."""
    if (i + 1) * k > len(draws):
        raise ValueError(f"basis {i} of dimension {k} needs {(i + 1) * k} draws; the family has {len(draws)}")
    return orthonormal_rows(draws[i * k:(i + 1) * k])


# ------------------------------------------------------------------ the edits

class TextEdit:
    """Not a hook: the replay rewrites each prompt's horizon x whole steps away (source_horizon: decades of the number,
    or rungs of the unit) and keeps the target's reasoning."""

    kind = "text"

    def __init__(self, source: str = "scale"):
        self.source = source

    def prompt_text(self, text: str, horizon: str, x: float) -> str:
        return with_horizon(text, horizon, self.target(horizon, x))

    def target(self, horizon: str, x: float) -> str:
        """The horizon the rewritten prompt states."""
        return source_horizon(horizon, whole_steps(x), self.source)


class PatchEdit:
    """h <- h + |x| * P (h_src - h) at each row's patched positions, h_src from the source prompt `decades` * sign(x)
    steps from the target's horizon (source_horizon: decades of the number, or rungs of the unit with source "unit";
    decades = 0 is the target itself). basis None: P = identity (the full patch); complement: P = I - U^T U, the full
    patch minus the basis's subspace (with the subspace patch it sums to the full patch). x = 0 is an exact no-op.

    The replay calls prepare(rep, items) before its batched passes, outside any hook, to run the source prompts;
    then delta() looks each row up by uid in ctx.rows, and its positions are ctx.mask's (the patch span)."""

    kind = "patch"

    def __init__(self, basis: np.ndarray | None = None, decades: int = 1, source: str = "scale",
                 complement: bool = False):
        if complement and basis is None:
            raise ValueError("a complement patch needs a basis")
        self.basis, self.decades, self.source, self.complement = basis, decades, source, complement
        self.sources: dict = {}            # (uid, sign) -> float32 [positions, d] on the model's device
        self.where = None                  # (span, layer) the sources were read at
        self._U = None

    def prepare(self, rep, items, span: str, layer: int) -> None:
        if self.where not in (None, (span, layer)):
            raise ValueError(f"this patch's sources are at {self.where}, not ({span!r}, {layer}): make a new PatchEdit")
        self.where = (span, layer)
        todo = [it for it in items if (it["uid"], 1) not in self.sources]
        if not todo:
            return
        for sign in (1, -1):
            states = rep.source_states(todo, self.decades * sign, span, layer, self.source)
            for it, s in zip(todo, states):
                self.sources[(it["uid"], sign)] = s

    def delta(self, h: torch.Tensor, x, ctx) -> torch.Tensor:
        out = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
        if float(x) == 0:
            return out
        if abs(float(x)) != 1:
            raise ValueError(f"a patch runs at x = ±1 (source ±{self.decades} {self.source} steps away), not {x}")
        sign = 1 if float(x) > 0 else -1
        if self.basis is not None and self._U is None:
            self._U = torch.as_tensor(self.basis, dtype=torch.float32, device=h.device)
        for i, row in enumerate(ctx.rows):
            pos = ctx.mask[i].nonzero().squeeze(1)
            src = self.sources[(row["uid"], sign)]
            if len(pos) != len(src):
                raise ValueError(f"{row['uid']}: {len(pos)} patched positions but {len(src)} source states")
            diff = src - h[i, pos].float()
            if self._U is None:
                out[i, pos] = diff
            else:
                inside = (diff @ self._U.T) @ self._U
                out[i, pos] = diff - inside if self.complement else inside
        return out

    @property
    def k(self) -> int | None:
        """The patched subspace's dimension, which its null bases match; None for the full and complement patches."""
        return None if self.basis is None or self.complement else len(self.basis)

    def fresh(self) -> "PatchEdit":
        """The same patch with no source states read yet (the scoring pass re-reads them under its own weights)."""
        return PatchEdit(self.basis, self.decades, self.source, self.complement)

    def target(self, horizon: str, x: float) -> str:
        """The horizon this edit at request x stands for: its source prompt's."""
        return source_horizon(horizon, self.decades * (1 if x > 0 else -1), self.source)


class RandomDeltaEdit(PatchEdit):
    """The null of a full patch: h <- h + |h_src - h| * u at each patched position, u a random unit vector drawn per
    (seed, uid, sign), so the kick has the patch's size but no source content. The source states are read as the full
    patch's are (or shared from one: `share_sources`), since the patch's size per item needs them."""

    def __init__(self, seed: int, decades: int = 1, source: str = "scale"):
        super().__init__(None, decades, source)
        self.seed = seed

    def share_sources(self, patch: PatchEdit) -> "RandomDeltaEdit":
        self.sources, self.where = patch.sources, patch.where
        return self

    def direction(self, uid: str, sign: int, d: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, zlib.crc32(uid.encode()), 1 if sign > 0 else 0])
        u = rng.standard_normal(d)
        return u / np.linalg.norm(u)

    def fresh(self) -> "RandomDeltaEdit":
        return RandomDeltaEdit(self.seed, self.decades, self.source)

    def delta(self, h: torch.Tensor, x, ctx) -> torch.Tensor:
        diff = super().delta(h, x, ctx)                   # the full patch's change, zero outside the span
        if float(x) == 0:
            return diff
        sign = 1 if float(x) > 0 else -1
        out = torch.zeros_like(diff)
        for i, row in enumerate(ctx.rows):
            for p in ctx.mask[i].nonzero().squeeze(1).tolist():
                u = torch.as_tensor(self.direction(f"{row['uid']}@{p}", sign, h.shape[-1]), dtype=torch.float32,
                                    device=h.device)
                out[i, p] = diff[i, p].norm() * u
        return out


class MeanDeltaEdit(PatchEdit):
    """h <- h + |x| * the patch's mean change at the patch span: +x adds mean_up, the average of source - target over
    prompts whose source is one unit rung up, -x mean_down, one rung down ([positions, d] each; replay_eval's
    delta_basis). The patch with its item-specific part removed: a fixed vector, no source prompt, so prepare reads
    nothing. A PatchEdit so that it takes the patch spans (the unit token for @horizon) in generation and scoring."""

    def __init__(self, mean_up: np.ndarray, mean_down: np.ndarray):
        super().__init__()
        self.means = {1: np.atleast_2d(mean_up).astype(np.float32), -1: np.atleast_2d(mean_down).astype(np.float32)}

    def prepare(self, rep, items, span: str, layer: int) -> None:
        pass

    def fresh(self) -> "MeanDeltaEdit":
        return self

    def delta(self, h: torch.Tensor, x, ctx) -> torch.Tensor:
        out = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
        if float(x) == 0:
            return out
        mean = torch.as_tensor(self.means[1 if float(x) > 0 else -1], device=h.device)
        for i in range(len(ctx.rows)):
            pos = ctx.mask[i].nonzero().squeeze(1)
            if len(pos) != len(mean):
                raise ValueError(f"{ctx.rows[i]['uid']}: {len(pos)} positions but a mean change over {len(mean)}")
            out[i, pos] = abs(float(x)) * mean
        return out


# ------------------------------------------------------------------ source-free edits (precision_card/SPEC.md)

class HorizonMap:
    """Where a stated horizon puts the unit token in a subspace, as a function of the horizon alone: coordinates
    c(horizon) = a_u + b_u * log10(number) in the rows of `basis` [k, d], one intercept and slope per unit u, fitted by
    least squares on states [n, d] of prompts stating `horizons` (the fit prompts at several unit rungs; no item under
    test). The slope is ridge-shrunk (`ridge`) so a unit seen with one number gets a flat line, not a wild one."""

    def __init__(self, basis: np.ndarray, states: np.ndarray, horizons, ridge: float = 1.0):
        self.basis = np.atleast_2d(np.asarray(basis, dtype=np.float64))
        coords = np.asarray(states, dtype=np.float64) @ self.basis.T              # [n, k]
        parsed = [split_horizon(h) for h in horizons]
        self.lines = {}                                                             # unit -> [2, k]: a, b
        for unit in sorted({u for _, u in parsed}):
            rows = [i for i, (_, u) in enumerate(parsed) if u == unit]
            X = np.array([[1.0, np.log10(parsed[i][0])] for i in rows])
            self.lines[unit] = np.linalg.solve(X.T @ X + np.diag([0.0, ridge]), X.T @ coords[rows])

    def coords(self, horizon: str) -> np.ndarray:
        number, unit = split_horizon(horizon)
        if unit not in self.lines:
            raise ValueError(f"{horizon!r}: the map saw no horizon in {unit}s")
        a, b = self.lines[unit]
        return a + b * np.log10(number)


class SourceFreeEdit(PatchEdit):
    """A horizon edit with no source prompt: at the unit token, the coordinates in the map's basis are set to where the
    map puts the target horizon (the stated one x unit rungs away), and every other direction is kept:
      set    h <- h + U^T (c(target) - U h)
      shift  h <- h + U^T (c(target) - c(stated)): the item's own offset from the map is kept.
    x is a whole number of rungs (+-1, +-2). A PatchEdit so that it takes the patch spans (horizon_last) in generation
    and scoring; prepare reads each item's stated horizon, no states."""

    MODES = ("set", "shift")

    def __init__(self, hmap: HorizonMap, mode: str = "set"):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, not {mode!r}")
        super().__init__(basis=hmap.basis)
        self.hmap, self.mode = hmap, mode
        self.horizons: dict = {}                                                    # uid -> stated horizon

    def prepare(self, rep, items, span: str, layer: int) -> None:
        if span != "horizon_last":
            raise ValueError(f"a source-free edit writes the unit token (horizon_last), not {span!r}")
        self.horizons.update({it["uid"]: rep.bank[it["uid"]]["horizon"] for it in items})

    def fresh(self) -> "SourceFreeEdit":
        return self

    def target(self, horizon: str, x: float) -> str:
        return unit_stepped_horizon(horizon, whole_steps(x))

    def delta(self, h: torch.Tensor, x, ctx) -> torch.Tensor:
        out = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
        if float(x) == 0:
            return out
        U = torch.as_tensor(self.basis, dtype=torch.float32, device=h.device)
        for i, row in enumerate(ctx.rows):
            pos = ctx.mask[i].nonzero().squeeze(1)
            if len(pos) != 1:
                raise ValueError(f"{row['uid']}: a source-free edit writes one token, not {len(pos)}")
            stated = self.horizons[row["uid"]]
            want = torch.as_tensor(self.hmap.coords(self.target(stated, x)), dtype=torch.float32, device=h.device)
            have = h[i, pos].float() @ U.T if self.mode == "set" else \
                torch.as_tensor(self.hmap.coords(stated), dtype=torch.float32, device=h.device)
            out[i, pos] = (want - have) @ U
        return out
