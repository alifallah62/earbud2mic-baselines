#!/usr/bin/env python3
"""Generate a two-mic training/test set: random rooms, front target talker, a competing
talker at another angle (often louder) and weak mic self-noise (--sensor none to drop it).
Ambient noise is off unless --ambient-noise or --noise-dir is given.

Each example is saved as
    <out>/<split>/<id>_mixture.wav   (N x 2, float32)
    <out>/<split>/<id>_target.wav    (label: target at the front mic, direct sound + first --early-ms ms;
                                         --early-ms 0 = full reverberation)
and one JSON line in <out>/<split>/meta.jsonl.
With --swap-pairs (default) every talker pair is rendered twice with their roles swapped:
the label always follows the FRONT talker, so a model can only win by using direction.

Examples:
    python make_dataset.py --speech-dir LibriSpeech/train-clean-5 --n 2000 --split train
    python make_dataset.py --speech-dir LibriSpeech/dev-clean-2 --n 200 --split test --seed 1
    python make_dataset.py --rir-bank razr_bank --speech-dir ...   # RAZR RIRs instead of the simulator
Without --speech-dir it uses synthetic speech-like signals (pipeline test only).
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.signal import resample_poly

from earbud2mic.coherence import direct_arrival, impose_diffuse_coherence, rebuild_late_tail
from earbud2mic.geometry import mic_positions
from earbud2mic.rir import load_rir_bank
from earbud2mic.scenes import Listener, Room, SceneConfig, convolve, diffuse_noise, mix, simulate_rir
from earbud2mic.signals import fit_length, load_wav, speech_like, write_wav


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="dataset")
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=100, help="number of examples")
    p.add_argument("--seed", type=int, default=0, help="use different seeds for train and test")
    p.add_argument("--fs", type=int, default=16000)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--layout", default="endfire", choices=["endfire", "broadside"])
    p.add_argument("--spacing", type=float, default=0.012)
    p.add_argument("--speech-dir", help="folder searched recursively for .wav/.flac speech")
    p.add_argument("--noise-dir", help="optional folder of ambient noise .wav (MUSAN noise, own recordings)")
    p.add_argument("--rir-bank", help="folder of RAZR .mat RIRs with fields h, fs, azimuth, room_id")
    p.add_argument("--front-tol", type=float, default=10.0, help="|azimuth| counted as 'front', deg")
    p.add_argument("--sir", type=float, nargs=2, default=[-6.0, 6.0])
    p.add_argument("--snr", type=float, nargs=2, default=[0.0, 20.0])
    p.add_argument("--sensor", type=lambda v: None if v == "none" else float(v), default=-30.0,
                   help="mic self-noise re target, dB, or 'none'")
    p.add_argument("--ambient-noise", action="store_true", help="add diffuse noise (implied by --noise-dir)")
    p.add_argument("--early-ms", type=float, default=50.0,
                   help="label keeps the direct sound and this much after it; 0 = full reverberation")
    p.add_argument("--rt60", type=float, nargs=2, default=[0.2, 0.8])
    p.add_argument("--dist", type=float, nargs=2, default=[0.8, 2.0])
    p.add_argument("--swap-pairs", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def list_audio(folder):
    files = []
    for ext in ("wav", "flac"):
        files += glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True)
    if not files:
        raise FileNotFoundError(f"no .wav/.flac under {folder}")
    return sorted(files)


def read_audio(path, fs):
    if not path.lower().endswith(".flac"):
        return load_wav(path, fs)
    try:
        import soundfile as sf
    except ImportError:
        raise SystemExit("FLAC needs 'soundfile': pip install soundfile")
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x[:, 0]
    if sr != fs:
        g = np.gcd(sr, fs)
        x = resample_poly(x, fs // g, sr // g)
    return x


def early_part(h_col, fs, early_ms, fade_ms=2.0):
    """Direct sound and reflections up to early_ms after it (short fade-out at the end)."""
    if early_ms <= 0:
        return h_col
    end = direct_arrival(h_col, fs) + int(early_ms * 1e-3 * fs)
    L = int(fade_ms * 1e-3 * fs)
    w = np.zeros(len(h_col))
    w[:end - L] = 1.0
    ramp = np.cos(0.5 * np.pi * np.arange(L) / L) ** 2
    seg = w[end - L:end]
    seg[:] = ramp[:len(seg)]
    return h_col * w


def speaker_id(path):  # LibriSpeech: .../<speaker>/<chapter>/<file>
    parts = os.path.normpath(path).split(os.sep)
    return parts[-3] if len(parts) >= 3 else os.path.basename(path)


def main():
    a = parse()
    rng = np.random.default_rng(a.seed)
    fs, n = a.fs, int(a.duration * a.fs)
    outdir = os.path.join(a.out, a.split)
    os.makedirs(outdir, exist_ok=True)
    mic_pos = mic_positions(a.layout, a.spacing)
    speech = list_audio(a.speech_dir) if a.speech_dir else None
    noises = list_audio(a.noise_dir) if a.noise_dir else None

    bank = None
    if a.rir_bank:
        bank = load_rir_bank(a.rir_bank, fs)
        for i, (h, f, m) in enumerate(bank):
            bank[i] = (rebuild_late_tail(h, fs, a.spacing)[0], f, m)
        print(f"loaded {len(bank)} RAZR RIRs (late tails made diffuse-coherent)")

    def get_speech(k):
        if speech is None:
            return speech_like(n, fs, f0=rng.uniform(90, 220), seed=int(rng.integers(1 << 30))), f"synthetic{k}"
        while True:
            p = speech[int(rng.integers(len(speech)))]
            x = read_audio(p, fs)
            if len(x) > 0.5 * n:
                return fit_length(x, n, rng), p

    meta_f = open(os.path.join(outdir, "meta.jsonl"), "a", encoding="utf-8")
    count, pair = 0, 0
    while count < a.n:
        (sa, pa), (sb, pb) = get_speech(0), get_speech(1)
        if speech is not None and speaker_id(pa) == speaker_id(pb):
            continue
        side_az = float(rng.choice([-1, 1]) * rng.uniform(40, 180))
        sir = rng.uniform(*a.sir)
        snr = rng.uniform(*a.snr)

        if bank is None:
            room = Room(dim=tuple(rng.uniform([3.5, 3.0, 2.4], [9.0, 7.0, 3.5])), rt60=rng.uniform(*a.rt60))
            lx, ly = np.array(room.dim[:2]) / 2 + rng.uniform(-0.5, 0.5, 2)
            cfg = SceneConfig(room=room, listener=Listener(pos=(lx, ly, 1.5),
                                                          yaw_deg=rng.uniform(0, 360)),
                              mic_pos=mic_pos, fs=fs, seed=int(rng.integers(1 << 30)))
            try:
                h_front = simulate_rir(cfg, 0.0, rng.uniform(*a.dist))
                h_side = simulate_rir(cfg, side_az, rng.uniform(*a.dist))
            except ValueError:  # source outside the room: draw again
                continue
            room_info = {"dim": room.dim, "rt60": room.rt60, "listener": cfg.listener.pos,
                         "yaw": cfg.listener.yaw_deg}
        else:
            rooms = sorted({m.get("room_id", 0) for _, _, m in bank})
            rid = rooms[int(rng.integers(len(rooms)))]
            cand = [(h, m) for h, _, m in bank if m.get("room_id", 0) == rid]
            wrap = lambda az: abs((az + 180) % 360 - 180)
            front = [c for c in cand if wrap(c[1].get("azimuth", 0)) <= a.front_tol]
            side = [c for c in cand if wrap(c[1].get("azimuth", 0)) > 30]
            if not front or not side:
                raise SystemExit(f"room {rid}: need RIRs at ~0 deg and at other angles")
            h_front, mf = front[int(rng.integers(len(front)))]
            h_side, ms = side[int(rng.integers(len(side)))]
            side_az = float(ms.get("azimuth", side_az))
            room_info = {"room_id": rid, "front_rir": mf["path"], "side_rir": ms["path"]}

        if noises:
            x = read_audio(noises[int(rng.integers(len(noises)))], fs)
            noise = np.stack(impose_diffuse_coherence(fit_length(x, n, rng), fit_length(x[::-1], n, rng),
                                                      a.spacing, fs), axis=1)
        elif a.ambient_noise:
            noise = diffuse_noise(n, fs, a.spacing, rng)
        else:
            noise = None

        roles = [(sa, pa, sb, pb)] + ([(sb, pb, sa, pa)] if a.swap_pairs else [])
        for k, (st, pt, si, pi) in enumerate(roles):
            if count >= a.n:
                break
            comps, mixture = mix(convolve(st, h_front), convolve(si, h_side), noise, sir, snr,
                                 a.sensor, fs, rng=rng)
            # mix() leaves the target at its own scale, so the label only needs the early RIR
            label = convolve(st, early_part(h_front[:, 0], fs, a.early_ms)[:, None])[:, 0]
            peak = np.max(np.abs(mixture)) + 1e-9
            scale = 0.5 / peak  # same scale for mixture and label
            uid = f"{a.split}_{count:06d}"
            write_wav(os.path.join(outdir, f"{uid}_mixture.wav"), mixture * scale, fs)
            write_wav(os.path.join(outdir, f"{uid}_target.wav"), label * scale, fs)
            meta_f.write(json.dumps({"id": uid, "pair": pair, "swapped": bool(k), "target_src": pt,
                                     "interferer_src": pi, "interferer_az": side_az, "sir_db": sir,
                                     "snr_db": snr if noise is not None else None, "early_ms": a.early_ms, "sensor_db": a.sensor, "layout": a.layout,
                                     "spacing": a.spacing, "fs": fs, **room_info}) + "\n")
            count += 1
        pair += 1
        if count % 50 == 0:
            print(f"{count}/{a.n}")
    meta_f.close()
    print(f"wrote {count} examples to {os.path.abspath(outdir)}")


if __name__ == "__main__":
    main()
