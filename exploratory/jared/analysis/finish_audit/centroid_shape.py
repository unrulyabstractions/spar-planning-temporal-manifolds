"""How far from a straight line each saved centroid curve is: own centroids of Gemma, Qwen3-8B and phi-4, and the
bridges' mapped centroids (another model's curve carried over by the fitted key). Exploratory, $0, CPU.

Per curve (25 centroids against t = log10 years):
    off-line share   share of centroid variance off the least-squares line c(t) = a + b t (steer_horizon.py's
                     `line_residual_share`)
    |b|              the line's slope norm per decade
    rms spread       root mean squared distance of the centroids from their mean
    arc / chord      summed adjacent-centroid distances over the first-to-last distance (1 for a straight, evenly
                     ordered curve)
    along ref        with @REF: the slope's component along the reference curve's own slope, over the reference's
                     |b| (how steep a mapped curve is along the receiving model's own horizon line), and the cosine
                     between the two slopes
Centroid noise (each centroid is a mean over a finite set of prompts) adds variance off any line, so the off-line share
is an upper bound on the curve's bend, and models with fewer or noisier centroid prompts read as more curved. A key
that were a rotation times a scale would carry the source curve's shape over unchanged; --key prints R's singular
values to check (the bridges' keys are not rotations, so the mapped shape can differ from the source's).

    python centroid_shape.py LABEL=FILE.npz:KEY[@REF.npz:REF_KEY] [...]   (KEY 'mapped' or 'source' in mapped_*.npz)
    python centroid_shape.py --key KEY_FILE.npz [...]
"""
import sys

import numpy as np


def load(spec: str) -> tuple[np.ndarray, np.ndarray]:
    path, key = spec.rsplit(":", 1)
    z = np.load(path)
    return z["targets"].astype(np.float64), z[key].astype(np.float64)


def slope(t: np.ndarray, C: np.ndarray) -> np.ndarray:
    dt = t - t.mean()
    return (dt[:, None] * (C - C.mean(0))).sum(0) / (dt ** 2).sum()


def shape(t: np.ndarray, C: np.ndarray) -> dict[str, float]:
    b = slope(t, C)
    fitted = C.mean(0)[None] + (t - t.mean())[:, None] * b[None]
    centred = ((C - C.mean(0)) ** 2).sum()
    steps = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
    return {"off-line share": float(((C - fitted) ** 2).sum() / centred),
            "|b| per decade": float(np.linalg.norm(b)),
            "rms spread": float(np.sqrt(centred / len(C))),
            "arc / chord": float(steps / np.linalg.norm(C[-1] - C[0]))}


def key_check(path: str) -> None:
    """R maps rows (source space) to the receiving space; for a scaled rotation, the singular values are all equal."""
    z = np.load(path)
    s = np.linalg.svd(z["R"].astype(np.float64), compute_uv=False)
    print(f"key {path}: R {z['R'].shape}, scale {float(z['scale']):.3f}; singular values of R: min {s.min():.4f}, "
          f"max {s.max():.4f} (all equal for a scaled rotation)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--key"]:
        for path in args[1:]:
            key_check(path)
        sys.exit()
    print(f"{'curve':44s} | off-line share | |b| per decade | rms spread | arc / chord | along ref, cosine")
    for spec in args:
        label, rest = spec.split("=", 1)
        curve, _, ref = rest.partition("@")
        t, C = load(curve)
        sh = shape(t, C)
        along = ""
        if ref:
            t_ref, C_ref = load(ref)
            assert np.allclose(t, t_ref), "the curve and its reference must share their targets"
            b, b_ref = slope(t, C), slope(t_ref, C_ref)
            along = f"{b @ b_ref / (b_ref @ b_ref):.2f}x, {b @ b_ref / np.linalg.norm(b) / np.linalg.norm(b_ref):.2f}"
        print(f"{label:44s} | {sh['off-line share']:14.3f} | {sh['|b| per decade']:14.1f} | {sh['rms spread']:10.1f} | "
              f"{sh['arc / chord']:11.2f} | {along}")
