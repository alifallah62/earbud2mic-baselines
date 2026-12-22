"""Room impulse responses: load RAZR exports, or use a small built-in shoebox simulator.

The built-in simulator is only a stand-in so the pipeline runs without MATLAB:
image sources up to `max_order` for the early part + an exponentially decaying noise
tail with diffuse-field coherence, scaled to the Sabine diffuse-field energy.
For real work use RAZR (any two-channel .mat export with fields h, fs).
Neither includes a head: on a real ear the head and pinna change the pair's directivity.
"""
import glob
import os

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from .geometry import C
from .coherence import impose_diffuse_coherence


def _frac_delay_add(h, pos, amp, half=32):
    """Add band-limited impulses (Hann-windowed sinc) at fractional sample positions."""
    n0 = np.floor(pos).astype(int)
    frac = pos - n0
    k = np.arange(-half + 1, half + 1)
    idx = n0[:, None] + k[None, :]
    t = k[None, :] - frac[:, None]
    vals = amp[:, None] * np.sinc(t) * 0.5 * (1 + np.cos(np.pi * t / half))
    ok = (idx >= 0) & (idx < len(h))
    np.add.at(h, idx[ok], vals[ok])


def shoebox_rir(room_dim, src, mics, fs, rt60, length_s=None, max_order=3,
                spacing=None, seed=None, c=C):
    """Return an N x M RIR for a point source and M omni mics (room coordinates, metres)."""
    room_dim = np.asarray(room_dim, float)
    src = np.asarray(src, float)
    mics = np.atleast_2d(mics)
    for p in np.vstack([src, mics]):
        if np.any(p <= 0) or np.any(p >= room_dim):
            raise ValueError(f"point {p} is outside the room {room_dim}")

    V = np.prod(room_dim)
    S = 2 * (room_dim[0] * room_dim[1] + room_dim[0] * room_dim[2] + room_dim[1] * room_dim[2])
    alpha = float(np.clip(0.161 * V / (S * rt60), 0.01, 0.99))
    beta = np.sqrt(1 - alpha)
    length_s = length_s or min(1.2 * rt60 + 0.05, 2.0)
    N, M = int(length_s * fs), len(mics)
    h = np.zeros((N, M))

    # image sources (Allen & Berkley)
    n = np.arange(-max_order, max_order + 1)
    grids = np.meshgrid(n, n, n, [0, 1], [0, 1], [0, 1], indexing="ij")
    nx, ny, nz, qx, qy, qz = [g.ravel() for g in grids]
    refl = (np.abs(nx - qx) + np.abs(nx) + np.abs(ny - qy) + np.abs(ny)
            + np.abs(nz - qz) + np.abs(nz))
    keep = refl <= max_order
    nx, ny, nz, qx, qy, qz, refl = [a[keep] for a in (nx, ny, nz, qx, qy, qz, refl)]
    img = np.stack([(1 - 2 * qx) * src[0] + 2 * nx * room_dim[0],
                    (1 - 2 * qy) * src[1] + 2 * ny * room_dim[1],
                    (1 - 2 * qz) * src[2] + 2 * nz * room_dim[2]], axis=1)
    direct_e = np.zeros(M)
    for m in range(M):
        dist = np.linalg.norm(img - mics[m], axis=1)
        _frac_delay_add(h[:, m], dist / c * fs, beta ** refl / (4 * np.pi * dist))
        direct_e[m] = (1 / (4 * np.pi * np.linalg.norm(src - mics[m]))) ** 2

    # late tail, diffuse-coherent between the mics
    rng = np.random.default_rng(seed)
    t = np.arange(N) / fs
    onset = np.linalg.norm(src - mics.mean(0)) / c + 0.004
    fade = np.clip((t - onset) / 0.02, 0, 1)
    env = np.exp(-6.9078 * t / rt60) * np.sin(0.5 * np.pi * fade) ** 2
    tails = rng.standard_normal((N, M)) * env[:, None]
    if M == 2:
        sp = spacing if spacing is not None else np.linalg.norm(mics[0] - mics[1])
        tails[:, 0], tails[:, 1] = impose_diffuse_coherence(tails[:, 0], tails[:, 1], sp, fs, c)

    e_rev = (1 - alpha) / (np.pi * S * alpha)  # Sabine diffuse energy, same scale as 1/(4 pi r)
    for m in range(M):
        e_early = np.sum(h[:, m] ** 2) - direct_e[m]
        e_tail = max(e_rev - e_early, 0.2 * e_rev)
        h[:, m] += tails[:, m] * np.sqrt(e_tail / (np.sum(tails[:, m] ** 2) + 1e-30))
    return h


def load_razr_mat(path, fs=None):
    """Load a RAZR export: .mat (saved with -v7) containing h (N x 2) and fs.
    Optional fields (azimuth, distance, room_id, rt60) are returned in `meta`."""
    d = loadmat(path, squeeze_me=True)
    h = np.atleast_2d(np.asarray(d["h"], float))
    if h.shape[0] < h.shape[1]:
        h = h.T
    fs_in = int(d["fs"])
    if fs and fs != fs_in:
        g = np.gcd(fs, fs_in)
        h = resample_poly(h, fs // g, fs_in // g, axis=0)
        fs_in = fs
    meta = {k: (v.item() if hasattr(v, "item") and np.size(v) == 1 else v)
            for k, v in d.items() if not k.startswith("__") and k not in ("h", "fs")}
    return h, fs_in, meta


def load_rir_bank(folder, fs=None):
    """Load every .mat in `folder` (two-channel RIR exports)."""
    bank = []
    for p in sorted(glob.glob(os.path.join(folder, "*.mat"))):
        h, f, meta = load_razr_mat(p, fs)
        meta["path"] = p
        bank.append((h, f, meta))
    if not bank:
        raise FileNotFoundError(f"no .mat files in {folder}")
    return bank


def tdoa_from_rir(h, fs, up=32, max_lag_s=0.001):
    """Direct-path time difference (mic2 - mic1, seconds) from a 2-ch RIR, via
    upsampled cross-correlation of the first few ms. Positive = arrives later at mic 2."""
    i0 = int(np.argmax(np.abs(h[: int(0.1 * fs), 0])))
    a, b = max(0, i0 - 32), i0 + 64
    seg = resample_poly(h[a:b], up, 1, axis=0)
    L = int(max_lag_s * fs * up)
    lags = np.arange(-L, L + 1)
    xc = [np.dot(seg[max(0, -l): len(seg) - max(0, l), 0],
                 seg[max(0, l): len(seg) - max(0, -l), 1]) for l in lags]
    return lags[int(np.argmax(xc))] / (fs * up)
