"""Spatial coherence tools.

Why this matters: for two mics ~1-2 cm apart, the late (diffuse) reverberation is
almost fully coherent below a few kHz (sinc(2 f d / c)). If a room simulator renders
the late tail independently per receiver, the two channels come out (nearly)
incoherent, which makes every beamformer - and any network trained on that data -
look much better in simulation than on real hardware.
"""
import numpy as np
from scipy.signal import csd, welch, stft, istft

from .geometry import C


def diffuse_coherence(freqs, spacing, c=C):
    return np.sinc(2.0 * np.asarray(freqs) * spacing / c)


def impose_diffuse_coherence(x1, x2, spacing, fs, c=C):
    """Mix two independent, equal-power signals so their coherence becomes sinc(2 f d / c).

    Symmetric square root of [[1, g], [g, 1]]:  y1 = a X1 + b X2,  y2 = b X1 + a X2,
    a = (sqrt(1+g) + sqrt(1-g)) / 2,  b = (sqrt(1+g) - sqrt(1-g)) / 2.
    Then E|Y1|^2 = E|Y2|^2 = 1 and E[Y1 Y2*] = g.
    """
    n = len(x1)
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    X1, X2 = np.fft.rfft(x1, nfft), np.fft.rfft(x2, nfft)
    g = diffuse_coherence(np.fft.rfftfreq(nfft, 1.0 / fs), spacing, c)
    a = 0.5 * (np.sqrt(1 + g) + np.sqrt(1 - g))
    b = 0.5 * (np.sqrt(1 + g) - np.sqrt(1 - g))
    y1 = np.fft.irfft(a * X1 + b * X2, nfft)[:n]
    y2 = np.fft.irfft(b * X1 + a * X2, nfft)[:n]
    return y1, y2


def measure_coherence(x1, x2, fs, nperseg=512):
    """Real part of the complex coherence (the diffuse-field coherence is real)."""
    f, pxy = csd(x1, x2, fs, nperseg=nperseg)
    _, pxx = welch(x1, fs, nperseg=nperseg)
    _, pyy = welch(x2, fs, nperseg=nperseg)
    return f, np.real(pxy) / np.sqrt(pxx * pyy + 1e-30)


def coherence_error(x1, x2, fs, spacing, fmax=None, nperseg=256, c=C):
    """Mean |measured - diffuse| coherence up to fmax."""
    f, coh = measure_coherence(x1, x2, fs, nperseg)
    fmax = fmax or fs / 2
    sel = (f > 50) & (f <= fmax)
    return float(np.mean(np.abs(coh[sel] - diffuse_coherence(f[sel], spacing, c))))


def direct_arrival(h_col, fs, search_s=0.1):
    n = int(search_s * fs)
    return int(np.argmax(np.abs(h_col[:n])))


def rebuild_late_tail(h, fs, spacing, t_mix_ms=50.0, seed=0, c=C, fade_ms=4.0):
    """Replace the late part of a 2-channel RIR with a diffuse-coherent tail.

    Works whatever the simulator did with the tail (independent, identical or anything
    in between): channel 1's tail keeps its time-frequency envelope, an independent
    copy with the same envelope is created with random phases, the pair is mixed to the
    diffuse coherence, and each channel is rescaled to its original tail energy.
    The early part (direct sound + early reflections, before t_mix) is left untouched.
    Returns (h_new, info).
    """
    h = np.asarray(h, float)
    assert h.ndim == 2 and h.shape[1] == 2, "expects an N x 2 RIR"
    rng = np.random.default_rng(seed)
    split = direct_arrival(h[:, 0], fs) + int(t_mix_ms * 1e-3 * fs)
    if split >= h.shape[0] - 256:
        return h.copy(), {"applied": False, "reason": "RIR shorter than mixing time"}

    t1, t2 = h[split:, 0], h[split:, 1]
    e1, e2 = np.sum(t1 ** 2), np.sum(t2 ** 2)
    err_before = coherence_error(t1, t2, fs, spacing, c=c)

    nper = 256
    _, _, T1 = stft(t1, fs, nperseg=nper)
    phase = np.exp(2j * np.pi * rng.random(T1.shape))
    _, nind = istft(np.abs(T1) * phase, fs, nperseg=nper)
    nind = np.pad(nind, (0, max(0, len(t1) - len(nind))))[: len(t1)]
    nind *= np.sqrt(e1 / (np.sum(nind ** 2) + 1e-30))

    y1, y2 = impose_diffuse_coherence(t1, nind, spacing, fs, c)
    y1 *= np.sqrt(e1 / (np.sum(y1 ** 2) + 1e-30))
    y2 *= np.sqrt(e2 / (np.sum(y2 ** 2) + 1e-30))

    h_new = h.copy()
    L = min(int(fade_ms * 1e-3 * fs), len(t1))
    w = np.ones(len(t1))
    w[:L] = np.sin(0.5 * np.pi * np.arange(L) / L) ** 2
    h_new[split:, 0] = (1 - w) * t1 + w * y1
    h_new[split:, 1] = (1 - w) * t2 + w * y2
    err_after = coherence_error(h_new[split:, 0], h_new[split:, 1], fs, spacing, c=c)
    return h_new, {"applied": True, "split_sample": int(split),
                   "coh_err_before": err_before, "coh_err_after": err_after}
