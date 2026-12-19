"""Free recheck on saved activations: does the Qwen3-8B horizon curve match Qwen3-14B's?
8B: raw think-off pre-label states (500 prompts, all layers). 14B: only the saved curve
(48 per-horizon means in their top-8 PC basis) at L27/30/33. Both from the same seed-0 bank.

PlatoKeySpec.md §1b. Run from jared/: python -m plato.precheck_8b_14b [RESULTS_HORIZON_DIR]
(default ~/SPAR/results/horizon/, which holds the E0 activations and the saved steering inputs)."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from scipy.linalg import orthogonal_procrustes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # jared/, for spar_horizon
from spar_horizon.steering import fit_cell

R = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "SPAR/results/horizon")
z8 = np.load(R / "exp0_Qwen3-8B_think-off_full/activations.npz")
z14 = np.load(R / "steering_inputs/inputs_Qwen3-14B_answer_slot_off.npz")
rng = np.random.default_rng(0)

hz = z8["horizons"]
ok = z8["kept"] & np.isfinite(hz) & (hz > 0)
log_h = np.log10(hz[ok])
pre = z8["region_prelabel"][0]
print("8B prompts with a horizon:", ok.sum(), " pre-label column", pre, repr(z8["tokens"][pre]))

curves14 = {L: (z14[f"off|pre-label|{L}|curve_logh"], z14[f"off|pre-label|{L}|curve_coords"]) for L in (27, 30, 33)}
lh14 = curves14[27][0]
print("14B curve horizons:", len(lh14), "range", lh14.min().round(2), lh14.max().round(2))

def rsa(a, b, n_perm=1000):
    da, db = pdist(a), pdist(b)
    rho = spearmanr(da, db)[0]
    null = [spearmanr(da, pdist(b[rng.permutation(len(b))]))[0] for _ in range(n_perm)]
    return rho, np.mean(np.array(null) >= rho), np.percentile(null, 99)

def heldout_procrustes(src, dst, logh):
    """Ceiling, not zero-shot: rotate 14B curve onto 8B's using even horizons, decode odd
    horizons by nearest 8B curve point. Returns MAE in decades and the random-rotation MAE."""
    tr, te = np.arange(0, len(logh), 2), np.arange(1, len(logh), 2)
    def decode(Rm):
        mapped = (src[te] - src[tr].mean(0)) @ Rm + dst[tr].mean(0)
        nearest = np.argmin(((mapped[:, None] - dst[None]) ** 2).sum(-1), 1)
        return np.mean(np.abs(logh[nearest] - logh[te]))
    s_tr, d_tr = src[tr] - src[tr].mean(0), dst[tr] - dst[tr].mean(0)
    Rm, _ = orthogonal_procrustes(s_tr, d_tr)
    Rm *= np.linalg.norm(d_tr) / np.linalg.norm(s_tr @ Rm)
    rand = [decode(np.linalg.qr(rng.normal(size=Rm.shape))[0] * np.linalg.norm(d_tr) / np.linalg.norm(s_tr)) for _ in range(200)]
    return decode(Rm), np.mean(rand)

print("\nlayer8B rel | best 14B match: RSA rho (p, null99) | held-out Procrustes MAE dec (random rot MAE)")
for L8 in range(6, 37, 3):
    X = z8[f"L{L8}"][ok, pre].astype(np.float64)
    cell = fit_cell(X, log_h)
    assert np.allclose(cell["curve_logh"], lh14), "horizon grids differ"
    c8 = cell["curve_coords"]
    row = []
    for L14, (_, c14) in curves14.items():
        rho, p, n99 = rsa(c8, c14)
        mae, mae_rand = heldout_procrustes(c14, c8, lh14)
        row.append(f"L{L14}: {rho:.2f} (p {p:.3f}, {n99:.2f}) | {mae:.2f} ({mae_rand:.2f})")
    print(f"L{L8:2d} {L8/36:.2f} | " + "   ".join(row))

# How horizon-like is each curve on its own: Spearman of curve distance with |delta log h|
dlog = pdist(lh14[:, None])
for L14, (_, c14) in curves14.items():
    print(f"14B L{L14}: rho(curve distance, |dlog h|) = {spearmanr(pdist(c14), dlog)[0]:.2f}")
X = z8["L27"][ok, pre].astype(np.float64)
print(f"8B  L27: rho(curve distance, |dlog h|) = {spearmanr(pdist(fit_cell(X, log_h)['curve_coords']), dlog)[0]:.2f}")
