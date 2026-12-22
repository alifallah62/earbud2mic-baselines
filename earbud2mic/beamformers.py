"""Classic two-mic baselines as frequency-domain weights W (F x M), output Y = W^H X.

All weights except the oracle are fixed (data independent), so each is an LTI filter:
  reference      - front mic only (what the listener gets without processing)
  das            - delay-and-sum steered to the front. With ~1 cm spacing it gives almost
                   no directivity at speech frequencies; keep it only as a sanity baseline.
  cardioid / hypercardioid / supercardioid
                 - first-order differential (null-steering) designs: unit gain to the
                   front, a null at 180 / 109.5 / 125.3 deg, with the low-frequency boost
                   limited by a white-noise-gain (WNG) floor. This is what hearing aids use.
  superdirective - MVDR against a diffuse noise field, regularised to the same WNG floor.
  oracle_mvdr    - MVDR with the true target RTF and true noise+interferer covariance
                   (needs ground truth): an upper bound for adaptive 2-mic beamforming.
Note: the STFT used here (32 ms frames) is for offline evaluation only, not for latency.
"""
import numpy as np
from scipy.signal import istft, stft

from .geometry import C, diffuse_coherence_matrix, steering_vector

NULLS = {"cardioid": 180.0, "hypercardioid": 109.47, "supercardioid": 125.26}


class Filterbank:
    def __init__(self, fs, nperseg=512, hop=128):
        self.fs, self.nperseg, self.noverlap = fs, nperseg, nperseg - hop
        self.freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)

    def analysis(self, x):  # x: N x M -> M x F x T
        _, _, X = stft(np.asarray(x).T, self.fs, nperseg=self.nperseg, noverlap=self.noverlap)
        return X

    def synthesis(self, Y, n):
        _, y = istft(Y, self.fs, nperseg=self.nperseg, noverlap=self.noverlap)
        return np.pad(y, (0, max(0, n - len(y))))[:n]


def apply_weights(W, X):
    return np.einsum("fm,mft->ft", W.conj(), X)


def process(W, x, fb: Filterbank):
    return fb.synthesis(apply_weights(W, fb.analysis(x)), len(x))


def w_reference(freqs, M, ref=0):
    W = np.zeros((len(freqs), M), complex)
    W[:, ref] = 1.0
    return W


def w_das(freqs, mic_pos, look_az=0.0, c=C):
    d = steering_vector(freqs, mic_pos, look_az, c=c)
    return d / d.shape[1]


def wng_db(W, D):
    """White-noise gain |w^H d|^2 / (w^H w) per frequency, dB."""
    num = np.abs(np.sum(W.conj() * D, axis=1)) ** 2
    return 10 * np.log10(num / (np.sum(np.abs(W) ** 2, axis=1) + 1e-30) + 1e-30)


def di_db(W, D, Gamma):
    """Directivity index |w^H d|^2 / (w^H Gamma w) per frequency, dB."""
    num = np.abs(np.sum(W.conj() * D, axis=1)) ** 2
    den = np.real(np.einsum("fm,fmn,fn->f", W.conj(), Gamma, W))
    return 10 * np.log10(num / (den + 1e-30) + 1e-30)


def w_null_steering(freqs, mic_pos, look_az=0.0, null_az=180.0, wng_min_db=-10.0, c=C):
    """Unit response to look_az and a null at null_az; where that needs more noise
    amplification than the WNG floor allows, the solution is Tikhonov-regularised
    (min ||D^H w - g||^2 + lam ||w||^2) with the smallest lam meeting the floor."""
    d0 = steering_vector(freqs, mic_pos, look_az, c=c)
    d1 = steering_vector(freqs, mic_pos, null_az, c=c)
    M = d0.shape[1]
    g = np.array([1.0, 0.0])
    W = np.zeros_like(d0)
    lams = np.concatenate([[0.0], np.logspace(-8, 3, 400)])
    for k in range(len(freqs)):
        D = np.stack([d0[k], d1[k]], axis=1)  # M x 2
        A = D @ D.conj().T
        for lam in lams:
            try:
                w = np.linalg.solve(A + lam * np.eye(M), D @ g)
            except np.linalg.LinAlgError:
                continue
            resp = np.vdot(w, d0[k])
            if abs(resp) < 1e-9:
                continue
            w = w / np.conj(resp)  # keep exactly unit gain to the front
            if 10 * np.log10(1.0 / np.real(np.vdot(w, w))) >= wng_min_db:
                break
        W[k] = w
    return W


def w_superdirective(freqs, mic_pos, look_az=0.0, wng_min_db=-10.0, c=C):
    d = steering_vector(freqs, mic_pos, look_az, c=c)
    G = diffuse_coherence_matrix(freqs, mic_pos, c)
    M = d.shape[1]
    W = np.zeros_like(d)
    for k in range(len(freqs)):
        for mu in np.concatenate([[1e-10], np.logspace(-8, 3, 400)]):
            a = np.linalg.solve(G[k] + mu * np.eye(M), d[k])
            w = a / np.vdot(d[k], a)
            if 10 * np.log10(1.0 / np.real(np.vdot(w, w))) >= wng_min_db:
                break
        W[k] = w
    return W


def w_oracle_mvdr(X_target, X_noise, ref=0, loading=1e-3):
    """X_*: M x F x T STFTs of the target-only and (interferer+noise+sensor) components."""
    M, F, _ = X_target.shape
    W = np.zeros((F, M), complex)
    for k in range(F):
        Rs = X_target[:, k] @ X_target[:, k].conj().T
        Rn = X_noise[:, k] @ X_noise[:, k].conj().T
        Rn += loading * np.real(np.trace(Rn)) / M * np.eye(M) + 1e-12 * np.eye(M)
        _, V = np.linalg.eigh(Rs)
        h = V[:, -1] / (V[ref, -1] + 1e-30)  # relative transfer function of the target
        a = np.linalg.solve(Rn, h)
        W[k] = a / np.vdot(h, a)
    return W


def beam_pattern(W, freqs, mic_pos, az_grid, c=C):
    """|W^H d(az)|^2 in dB, F x A."""
    B = np.stack([np.sum(W.conj() * steering_vector(freqs, mic_pos, a, c=c), axis=1)
                  for a in az_grid], axis=1)
    return 20 * np.log10(np.abs(B) + 1e-12)


def fixed_beamformers(freqs, mic_pos, wng_min_db=-10.0, c=C):
    M = len(mic_pos)
    out = {"reference": w_reference(freqs, M), "das": w_das(freqs, mic_pos, c=c)}
    for name, null in NULLS.items():
        out[name] = w_null_steering(freqs, mic_pos, 0.0, null, wng_min_db, c)
    out["superdirective"] = w_superdirective(freqs, mic_pos, 0.0, wng_min_db, c)
    return out
