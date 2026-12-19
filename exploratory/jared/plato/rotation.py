"""The Plato's Key map between two models' hidden states (Hazy Research blog, 2026-11-25).

    z_B = mu_B + s (z_A - mu_A) R

R [d_A, d_B] has orthonormal rows or columns (a rotation, or a semi-orthogonal map when the widths differ) and is the
orthogonal Procrustes solution on paired, centered states; s is one global scale. The post writes
s = ||Z~_A|| / ||Z~_B||, which would map A's spread onto B's inverted; we use ||Z~_B|| / ||Z~_A|| so that mapped
states have the recipient's spread (the post's own point: "keeping the recipient's usual scale matters"), and check
it on held-out anchors.

States are rows: Z [n, d].
"""

import numpy as np
import torch


def fit_key(za, zb, device="cpu"):
    """Closed-form fit on paired rows za [n, d_A], zb [n, d_B]. The SVD of the [d_A, d_B] cross-covariance takes
    minutes on a CPU at 4096 x 5376, so it runs in torch (float32) on `device`; the key comes back as numpy."""
    a = torch.as_tensor(np.asarray(za), dtype=torch.float32, device=device)
    b = torch.as_tensor(np.asarray(zb), dtype=torch.float32, device=device)
    mu_a, mu_b = a.mean(0), b.mean(0)
    a, b = a - mu_a, b - mu_b
    u, _, vt = torch.linalg.svd(a.T @ b, full_matrices=False)
    key = {"mu_a": mu_a, "mu_b": mu_b, "R": u @ vt, "scale": torch.linalg.norm(b) / torch.linalg.norm(a)}
    return {k: v.double().cpu().numpy() for k, v in key.items()}


def map_states(key, za):
    """Model A states [n, d_A] -> model B space [n, d_B]."""
    return key["mu_b"] + key["scale"] * (np.asarray(za, np.float64) - key["mu_a"]) @ key["R"]


def map_direction(key, d):
    """A difference of model A states (e.g. a long-minus-short mean difference) -> model B; the means cancel."""
    return key["scale"] * np.asarray(d, np.float64) @ key["R"]


def random_key(key, rng, device="cpu"):
    """Control: the same means with a random semi-orthogonal R, scaled to the key's root-mean-square gain (for a
    rotation key that is its own scale; a general linear key, plato.keys, has R = W and scale 1). The QR runs in
    torch on `device`: A3 draws hundreds of these at 4096 x 5376."""
    d_a, d_b = key["R"].shape
    gain = float(key["scale"]) * np.linalg.norm(key["R"]) / np.sqrt(min(d_a, d_b))
    noise = torch.as_tensor(rng.normal(size=(max(d_a, d_b), min(d_a, d_b))), dtype=torch.float64, device=device)
    q = torch.linalg.qr(noise)[0].cpu().numpy()
    return {**key, "R": q if d_a >= d_b else q.T, "scale": np.float64(gain)}


def shuffled_key(za, zb, rng, device="cpu"):
    """Control: the key fit with the anchor pairing shuffled."""
    return fit_key(za, np.asarray(zb)[rng.permutation(len(zb))], device)
