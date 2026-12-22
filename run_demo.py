#!/usr/bin/env python3
"""Two-mic earbud demo: sanity checks, classic baselines across interferer angles,
beam patterns, and listening examples.

Runs offline with only numpy/scipy/matplotlib:
    python run_demo.py                                   # built-in room simulator, synthetic speech
    python run_demo.py --target a.wav --interferer b.wav # your own speech
    python run_demo.py --razr-dir razr_export            # RIRs exported from a room simulator such as RAZR
"""
import argparse
import sys
import json
import os

import numpy as np

from earbud2mic.beamformers import (Filterbank, beam_pattern, di_db, fixed_beamformers,
                                    w_oracle_mvdr, wng_db)
from earbud2mic.coherence import coherence_error, rebuild_late_tail
from earbud2mic.geometry import C, diffuse_coherence_matrix, mic_positions, steering_vector
from earbud2mic.metrics import evaluate_linear
from earbud2mic.rir import load_razr_mat, tdoa_from_rir
from earbud2mic.scenes import CONDITIONS, Room, SceneConfig, convolve, diffuse_noise, mix, simulate_rir
from earbud2mic.signals import fit_length, load_wav, speech_like, write_wav


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", default="endfire", choices=["endfire", "broadside"])
    p.add_argument("--spacing", type=float, default=0.012, help="mic spacing in metres")
    p.add_argument("--fs", type=int, default=16000)
    p.add_argument("--rt60", type=float, default=0.35)
    p.add_argument("--dist", type=float, default=1.2, help="talker distance, m")
    p.add_argument("--angles", type=float, nargs="+", default=[60, 90, 135, 180],
                   help="interferer azimuths (deg, 0 = front, +90 = left)")
    p.add_argument("--sir", type=float, default=-3.0, help="target/interferer dB (negative = interferer louder)")
    p.add_argument("--snr", type=float, default=5.0, help="target/ambient-noise dB")
    p.add_argument("--sensor", type=float, default=-30.0, help="mic self-noise re target, dB")
    p.add_argument("--wng-min", type=float, default=-10.0, help="white-noise-gain floor, dB")
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--target", help="target speech wav (front talker)")
    p.add_argument("--interferer", help="interfering speech wav")
    p.add_argument("--noise", help="ambient noise wav (mono -> made diffuse; stereo -> used as recorded)")
    p.add_argument("--razr-dir", help="folder with target.mat and interferer_<az>.mat (h N x 2, fs)")
    p.add_argument("--no-tail-fix", action="store_true", help="keep RAZR late tails as exported")
    p.add_argument("--out", default="demo_out")
    return p.parse_args()


def get_rir(args, cfg, name, az, seed):
    if args.razr_dir:
        path = os.path.join(args.razr_dir, f"{name}.mat")
        h, _, _ = load_razr_mat(path, args.fs)
        if not args.no_tail_fix:
            h, info = rebuild_late_tail(h, args.fs, args.spacing)
            print(f"  {os.path.basename(path)}: late-tail coherence error "
                  f"{info.get('coh_err_before', float('nan')):.2f} -> {info.get('coh_err_after', float('nan')):.2f}")
        return h
    return simulate_rir(cfg, az, args.dist, seed=seed)


def sanity_checks(args, cfg, mic_pos, fs):
    print("\n[1] Sanity checks")
    ok = True
    # direct-path TDOA vs geometry (front mic = index 0)
    for az in (0, 90, 180):
        h = simulate_rir(cfg, az, args.dist, seed=1)
        meas = tdoa_from_rir(h, fs)
        u = np.array([np.cos(np.deg2rad(az)), np.sin(np.deg2rad(az)), 0])
        expect = -(mic_pos[1] - mic_pos[0]) @ u / C
        good = abs(meas - expect) < 2e-6
        ok &= good
        print(f"  TDOA source at {az:>3} deg: measured {meas*1e6:6.1f} us, expected {expect*1e6:6.1f} us  "
              f"{'OK' if good else 'CHECK'}")
    # diffuse coherence of the simulated noise and tail
    rng = np.random.default_rng(3)
    nz = diffuse_noise(fs * 10, fs, args.spacing, rng)
    e = coherence_error(nz[:, 0], nz[:, 1], fs, args.spacing)
    ok &= e < 0.05
    print(f"  diffuse noise coherence error {e:.3f}  {'OK' if e < 0.05 else 'CHECK'}")
    h = simulate_rir(cfg, 0, args.dist, seed=2)
    h_bad = h.copy()
    split = int(np.argmax(np.abs(h[:, 0]))) + int(0.05 * fs)
    h_bad[split:, 1] = np.random.default_rng(9).permutation(h_bad[split:, 1])  # destroy coherence
    _, info = rebuild_late_tail(h_bad, fs, args.spacing)
    good = info["coh_err_after"] < info["coh_err_before"]
    ok &= good
    print(f"  tail fix on an incoherent tail: error {info['coh_err_before']:.2f} -> {info['coh_err_after']:.2f}  "
          f"{'OK' if good else 'CHECK'}")
    return ok


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse()
    fs = args.fs
    os.makedirs(args.out, exist_ok=True)
    mic_pos = mic_positions(args.layout, args.spacing)
    cfg = SceneConfig(room=Room(rt60=args.rt60), mic_pos=mic_pos, fs=fs)
    fb = Filterbank(fs)
    rng = np.random.default_rng(0)
    n = int(args.duration * fs)

    print(f"Array: {args.layout}, {args.spacing*100:.1f} cm | room {cfg.room.dim} m, RT60 {args.rt60} s | "
          f"talkers at {args.dist} m | SIR {args.sir} dB, SNR {args.snr} dB, sensor {args.sensor} dB")
    sanity_checks(args, cfg, mic_pos, fs)

    s_t = fit_length(load_wav(args.target, fs), n) if args.target else speech_like(n, fs, 115, seed=1)
    s_i = fit_length(load_wav(args.interferer, fs), n) if args.interferer else speech_like(n, fs, 190, seed=2)
    if args.noise:
        from scipy.io import wavfile
        _, raw = wavfile.read(args.noise)
        if raw.ndim == 2 and raw.shape[1] >= 2:
            noise = fit_length(load_wav(args.noise, fs, mono=False)[:, :2], n)
        else:
            from earbud2mic.coherence import impose_diffuse_coherence
            x = load_wav(args.noise, fs)
            a, b = fit_length(x, n, rng), fit_length(np.roll(x, len(x) // 2), n, rng)
            noise = np.stack(impose_diffuse_coherence(a, b, args.spacing, fs), axis=1)
    else:
        noise = diffuse_noise(n, fs, args.spacing, rng)

    print("\n[2] Rendering scenes")
    target = convolve(s_t, get_rir(args, cfg, "target", 0.0, seed=10))
    weights = fixed_beamformers(fb.freqs, mic_pos, args.wng_min)

    # beam metrics
    D0 = steering_vector(fb.freqs, mic_pos, 0.0)
    G = diffuse_coherence_matrix(fb.freqs, mic_pos)
    bands = [250, 500, 1000, 2000, 4000]
    idx = [int(np.argmin(np.abs(fb.freqs - f))) for f in bands]
    print("\n[3] Directivity index / white-noise gain (dB) at " + ", ".join(f"{f} Hz" for f in bands))
    for name, W in weights.items():
        di, wg = di_db(W, D0, G), wng_db(W, D0)
        print(f"  {name:15s} DI " + " ".join(f"{di[i]:5.1f}" for i in idx) +
              "  | WNG " + " ".join(f"{wg[i]:6.1f}" for i in idx))

    rows = []
    listen_angle = 90.0 if 90.0 in args.angles else args.angles[0]
    for az in args.angles:
        interf = convolve(s_i, get_rir(args, cfg, f"interferer_{int(az)}", az, seed=20 + int(az)))
        for cond, (use_i, use_n) in CONDITIONS.items():
            if cond == "clean" and az != args.angles[0]:
                continue
            comps, mixture = mix(target, interf if use_i else None, noise if use_n else None,
                                 args.sir, args.snr, args.sensor, fs, rng=np.random.default_rng(5))
            Ws = dict(weights)
            Xt = fb.analysis(comps["target"])
            Xn = fb.analysis(sum(v for k, v in comps.items() if k != "target"))
            Ws["oracle_mvdr"] = w_oracle_mvdr(Xt, Xn)
            for name, W in Ws.items():
                m, y, _ = evaluate_linear(W, comps, fb)
                rows.append({"interferer_az": az if use_i else None, "condition": cond, "method": name, **m})
                if az == listen_angle and cond == "both":
                    write_wav(os.path.join(args.out, f"both_{int(az)}deg_{name}.wav"), y, fs)
            if az == listen_angle and cond == "both":
                write_wav(os.path.join(args.out, f"both_{int(az)}deg_target_reference.wav"), comps["target"][:, 0], fs)
                write_wav(os.path.join(args.out, f"both_{int(az)}deg_mixture_2ch.wav"), mixture, fs)

    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    report = make_report(rows, args)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\n[4] Results (condition 'both')\n" + report.split("## Condition: both")[1].split("## ")[0])
    plot_patterns(weights, fb.freqs, mic_pos, D0, G, os.path.join(args.out, "beam_patterns.png"), args)
    print(f"Wrote results, WAVs and plots to {os.path.abspath(args.out)}")


def make_report(rows, args):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lines = [f"# Two-mic baselines ({args.layout}, {args.spacing*100:.1f} cm, RT60 {args.rt60} s, "
             f"SIR {args.sir} dB, SNR {args.snr} dB)\n",
             "Reference = reverberant target at the front mic. Gains in dB; positive = better.\n"]
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        lines.append(f"## Condition: {cond}\n")
        angles = list(dict.fromkeys(r["interferer_az"] for r in sub))
        hdr = "| method | " + " | ".join(
            (f"{a:g}°: ΔSIR / ΔSNR / SI-SDRi" if a is not None else "ΔSNR / SI-SDRi / target SI-SDR")
            for a in angles) + " |"
        lines += [hdr, "|" + "---|" * (len(angles) + 1)]
        for mth in methods:
            cells = []
            for a in angles:
                r = next(x for x in sub if x["method"] == mth and x["interferer_az"] == a)
                if a is None:
                    cells.append(f"{r.get('snr_gain', 0):.1f} / {r['si_sdr_imp']:.1f} / {r['target_si_sdr']:.1f}")
                else:
                    cells.append(f"{r.get('sir_gain', float('nan')):.1f} / "
                                 f"{r.get('snr_gain', float('nan')):.1f} / {r['si_sdr_imp']:.1f}")
            lines.append(f"| {mth} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def plot_patterns(weights, freqs, mic_pos, D0, G, path, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [k for k in ("das", "cardioid", "hypercardioid", "superdirective") if k in weights]
    az = np.arange(0, 361, 2)
    fsel = [500, 1000, 2000, 4000]
    fig = plt.figure(figsize=(14, 7.5))
    for j, name in enumerate(show):
        ax = fig.add_subplot(2, len(show), j + 1, projection="polar")
        B = beam_pattern(weights[name], freqs, mic_pos, az)
        for f in fsel:
            k = int(np.argmin(np.abs(freqs - f)))
            ax.plot(np.deg2rad(az), np.clip(B[k], -30, 10), label=f"{f} Hz")
        ax.set_ylim(-30, 10)
        ax.set_theta_zero_location("N")
        ax.set_title(name, pad=14)
        if j == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(-0.35, -0.15), fontsize=8)
    ax1 = fig.add_subplot(2, 2, 3)
    ax2 = fig.add_subplot(2, 2, 4)
    for name in show:
        ax1.semilogx(freqs[1:], di_db(weights[name], D0, G)[1:], label=name)
        ax2.semilogx(freqs[1:], wng_db(weights[name], D0)[1:], label=name)
    ax1.set(xlabel="Hz", ylabel="DI (dB)", title="Directivity index (diffuse field)", xlim=(100, freqs[-1]))
    ax2.set(xlabel="Hz", ylabel="WNG (dB)", title=f"White-noise gain (floor {args.wng_min} dB)", xlim=(100, freqs[-1]))
    for a in (ax1, ax2):
        a.grid(True, which="both", alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"{args.layout} pair, {args.spacing*100:.1f} cm (0° = front, polar radius in dB)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
