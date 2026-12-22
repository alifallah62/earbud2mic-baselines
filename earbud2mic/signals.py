"""Audio I/O and test signals (no external packages beyond numpy/scipy)."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, resample_poly, sosfilt


def load_wav(path, fs, mono=True):
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x / float(np.iinfo(x.dtype).max)
    elif x.dtype.kind == "u":
        x = (x - 128) / 128.0
    x = np.asarray(x, float)
    if mono and x.ndim == 2:
        x = x[:, 0]
    if sr != fs:
        g = np.gcd(sr, fs)
        x = resample_poly(x, fs // g, sr // g, axis=0)
    return x


def write_wav(path, x, fs):
    """Float32 WAV: no clipping and no per-file normalisation, so files written
    with the same scale can be compared at the same playback level."""
    wavfile.write(path, fs, np.asarray(x, np.float32))


def fit_length(x, n, rng=None):
    """Loop or crop to n samples (random crop if rng is given)."""
    if len(x) >= n:
        s = 0 if rng is None else int(rng.integers(0, len(x) - n + 1))
        return x[s:s + n]
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def pink_noise(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X))
    f[0] = 1
    x = np.fft.irfft(X / np.sqrt(f), n)
    return x / np.std(x)


def _resonator(x, fc, bw, fs):
    r = np.exp(-np.pi * bw / fs)
    th = 2 * np.pi * fc / fs
    return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def speech_like(n, fs, f0=120.0, seed=0):
    """Crude speech stand-in: voiced harmonics with drifting f0, three formants,
    ~4 Hz syllabic bursts with pauses, and some fricative noise. Only for running the
    pipeline offline - use real speech (e.g. Mini LibriSpeech) for anything you report."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    drift = sosfilt(butter(2, 3, fs=fs, output="sos"), rng.standard_normal(n))
    drift /= np.max(np.abs(drift)) + 1e-12
    f0t = f0 * (1 + 0.08 * np.sin(2 * np.pi * 0.6 * t + rng.random() * 6) + 0.06 * drift)
    phase = 2 * np.pi * np.cumsum(f0t) / fs
    K = int((fs / 2 - 500) // (f0 * 1.2))
    src = sum(np.sin(k * phase) / k for k in range(1, K + 1))
    formants = rng.uniform([450, 1200, 2300], [750, 1900, 3000])
    voiced = sum(g * _resonator(src, fc, bw, fs)
                 for fc, bw, g in zip(formants, (90, 120, 160), (1.0, 0.6, 0.35)))
    fric = sosfilt(butter(4, 3500, "hp", fs=fs, output="sos"), rng.standard_normal(n)) * 0.15

    env = np.zeros(n)
    pos = int(0.1 * fs)
    while pos < n:
        dur = int(rng.uniform(0.12, 0.25) * fs)
        seg = np.hanning(dur) * rng.uniform(0.5, 1.0)
        env[pos:pos + dur] += seg[: max(0, min(dur, n - pos))]
        pos += dur + int((rng.uniform(0.6, 1.2) if rng.random() < 0.15 else rng.uniform(0.0, 0.08)) * fs)
    fric_env = env * (rng.random(n) < 1.0) * (np.sin(2 * np.pi * 1.7 * t + rng.random() * 6) > 0.6)
    x = voiced * env + fric * fric_env
    return x / (np.std(x[env > 0.05]) + 1e-12) * 0.05
