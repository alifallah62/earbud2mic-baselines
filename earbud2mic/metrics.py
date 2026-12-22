"""Objective metrics. All are relative to the reverberant target at the reference mic."""
import numpy as np

from .beamformers import Filterbank, apply_weights


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def si_sdr(est, ref):
    est, ref = est - np.mean(est), ref - np.mean(ref)
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-30)
    s = a * ref
    return float(db(np.sum(s ** 2) / (np.sum((est - s) ** 2) + 1e-30)))


def evaluate_linear(W, comps, fb: Filterbank, ref=0):
    """Push every component through the same fixed weights and report:
       sir_gain / snr_gain : change of target-to-interferer / target-to-(noise+sensor) ratio (dB)
       target_si_sdr       : how much the beamformer alone distorts the target (dB, higher = less)
       si_sdr, si_sdr_imp  : on the full mixture, absolute and improvement over the front mic
    Returns (metrics dict, processed output, processed components)."""
    n = len(comps["target"])
    out = {k: fb.synthesis(apply_weights(W, fb.analysis(v)), n) for k, v in comps.items()}
    y = sum(out.values())
    x_ref = sum(v[:, ref] for v in comps.values())
    t_ref = comps["target"][:, ref]
    noise_in = sum(np.sum(comps[k][:, ref] ** 2) for k in ("noise", "sensor") if k in comps)
    noise_out = sum(np.sum(out[k] ** 2) for k in ("noise", "sensor") if k in out)
    pt_in, pt_out = np.sum(t_ref ** 2), np.sum(out["target"] ** 2)
    m = {"target_si_sdr": si_sdr(out["target"], t_ref),
         "si_sdr": si_sdr(y, t_ref),
         "si_sdr_imp": si_sdr(y, t_ref) - si_sdr(x_ref, t_ref)}
    if "interferer" in comps:
        m["sir_gain"] = float(db(pt_out / np.sum(out["interferer"] ** 2))
                              - db(pt_in / np.sum(comps["interferer"][:, ref] ** 2)))
    if noise_in > 0:
        m["snr_gain"] = float(db(pt_out / noise_out) - db(pt_in / noise_in))
    return m, y, out
