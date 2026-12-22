"""Scene rendering and mixing with controlled SIR / SNR.

Every scene is kept as separate 2-channel components (target, interferer, noise,
sensor noise). The training/evaluation reference is the target component at the
reference mic (reverberant). Because all baselines here are linear, each component
can be pushed through a beamformer separately to measure exactly what it does to
target, interferer and noise.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import fftconvolve

from .coherence import impose_diffuse_coherence
from .geometry import C, head_to_room, source_position
from .rir import shoebox_rir
from .signals import pink_noise

CONDITIONS = {  # name: (interferer on, ambient noise on)
    "clean": (False, False),
    "noise": (False, True),
    "interferer": (True, False),
    "both": (True, True),
}


@dataclass
class Room:
    dim: tuple = (5.0, 4.0, 2.7)
    rt60: float = 0.35


@dataclass
class Listener:
    pos: tuple = (2.4, 2.0, 1.5)
    yaw_deg: float = 0.0  # look direction in the room (0 = +x)


@dataclass
class SceneConfig:
    room: Room = field(default_factory=Room)
    listener: Listener = field(default_factory=Listener)
    mic_pos: np.ndarray = None  # head frame, M x 3
    fs: int = 16000
    max_order: int = 3
    seed: int = 0


def convolve(sig, h):
    return np.stack([fftconvolve(sig, h[:, m])[: len(sig)] for m in range(h.shape[1])], axis=1)


def simulate_rir(cfg: SceneConfig, az_deg, dist, el_deg=0.0, seed=None):
    mics_room = head_to_room(cfg.listener.pos, cfg.listener.yaw_deg, cfg.mic_pos)
    src_room = source_position(cfg.listener.pos, cfg.listener.yaw_deg, az_deg, dist, el_deg)
    spacing = np.linalg.norm(cfg.mic_pos[0] - cfg.mic_pos[1])
    return shoebox_rir(cfg.room.dim, src_room, mics_room, cfg.fs, cfg.room.rt60,
                       max_order=cfg.max_order, spacing=spacing,
                       seed=cfg.seed if seed is None else seed)


def diffuse_noise(n, fs, spacing, rng, kind="pink", c=C):
    """Two-channel isotropic noise with diffuse coherence (cafe ambience stand-in)."""
    gen = pink_noise if kind == "pink" else (lambda k, r: r.standard_normal(k))
    y1, y2 = impose_diffuse_coherence(gen(n, rng), gen(n, rng), spacing, fs, c)
    return np.stack([y1, y2], axis=1)


def active_power(x, fs, frame_s=0.02, floor_db=-40.0):
    """Mean power over frames within `floor_db` of the loudest frame (simple VAD)."""
    L = int(frame_s * fs)
    nfr = max(1, len(x) // L)
    p = np.mean(x[: nfr * L].reshape(nfr, L) ** 2, axis=1)
    act = p > p.max() * 10 ** (floor_db / 10)
    return float(np.mean(p[act])) if np.any(act) else float(np.mean(x ** 2) + 1e-30)


def mix(target, interferer=None, noise=None, sir_db=0.0, snr_db=5.0, sensor_db=-30.0,
        fs=16000, ref=0, rng=None):
    """Scale components relative to the target's active level at the reference mic.

    sir_db    : target / interferer (active levels, ref mic)
    snr_db    : target / ambient noise
    sensor_db : uncorrelated mic self-noise relative to the target (MEMS ~ -30 dB for
                speech at ~1 m); it is what punishes beamformers with poor white-noise gain.
    Returns (components dict, mixture N x M).
    """
    rng = rng or np.random.default_rng(0)
    pt = active_power(target[:, ref], fs)
    comps = {"target": target}
    if interferer is not None:
        comps["interferer"] = interferer * np.sqrt(pt / active_power(interferer[:, ref], fs) * 10 ** (-sir_db / 10))
    if noise is not None:
        comps["noise"] = noise * np.sqrt(pt / np.mean(noise[:, ref] ** 2) * 10 ** (-snr_db / 10))
    if sensor_db is not None:
        comps["sensor"] = rng.standard_normal(target.shape) * np.sqrt(pt * 10 ** (sensor_db / 10))
    mixture = sum(comps.values())
    return comps, mixture
