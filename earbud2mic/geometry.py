"""Array geometry, head frame <-> room frame, far-field steering vectors."""
import numpy as np

C = 343.0  # speed of sound, m/s


def mic_positions(layout="endfire", spacing=0.012):
    """Mic positions (M x 3) in the head frame, relative to the device centre.

    endfire   : front/back pair along the look direction (typical hearing-aid / earbud pair)
    broadside : pair perpendicular to the look direction (cannot tell front from back!)
    Index 0 is the reference mic (the front mic for 'endfire').
    """
    h = spacing / 2.0
    if layout == "endfire":
        return np.array([[h, 0.0, 0.0], [-h, 0.0, 0.0]])
    if layout == "broadside":
        return np.array([[0.0, h, 0.0], [0.0, -h, 0.0]])
    raise ValueError(f"unknown layout {layout!r}")


def unit_vector(az_deg, el_deg=0.0):
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def rotation_yaw(yaw_deg):
    p = np.deg2rad(yaw_deg)
    return np.array([[np.cos(p), -np.sin(p), 0.0], [np.sin(p), np.cos(p), 0.0], [0.0, 0.0, 1.0]])


def head_to_room(listener_pos, yaw_deg, rel_points):
    """Map head-frame offsets (K x 3) to room coordinates."""
    rel_points = np.atleast_2d(rel_points)
    return np.asarray(listener_pos, float) + rel_points @ rotation_yaw(yaw_deg).T


def source_position(listener_pos, yaw_deg, az_deg, dist, el_deg=0.0):
    return head_to_room(listener_pos, yaw_deg, dist * unit_vector(az_deg, el_deg))[0]


def steering_vector(freqs, mic_pos, az_deg, el_deg=0.0, c=C, ref=0):
    """Far-field relative transfer vector d(f) (F x M), normalised to the reference mic."""
    u = unit_vector(az_deg, el_deg)
    tau = -(np.asarray(mic_pos) @ u) / c  # arrival time relative to the array centre
    tau = tau - tau[ref]
    return np.exp(-2j * np.pi * np.outer(np.asarray(freqs), tau))


def diffuse_coherence_matrix(freqs, mic_pos, c=C):
    """Spherically isotropic (diffuse) noise coherence, F x M x M: sinc(2 f d_ij / c)."""
    mic_pos = np.asarray(mic_pos)
    dij = np.linalg.norm(mic_pos[:, None, :] - mic_pos[None, :, :], axis=-1)
    return np.sinc(2.0 * np.asarray(freqs)[:, None, None] * dij[None] / c)
