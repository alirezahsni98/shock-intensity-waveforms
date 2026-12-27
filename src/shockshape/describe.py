"""Descriptive counts over the raw waveforms, for the Stage 7 report.

Written 27 September 2026. The counts here describe the data and test nothing.
Each rule was written into outputs/notes/stage7_decisions.md and committed before
anything was counted, so that the rule could not be adjusted after seeing the
result.
"""

import numpy as np

from shockshape.parse import magnitude


def z_dip_at_peak(events):
    """Return one boolean per event: True where the main hit of the shock is a downward jolt along Z.

    Convention (fixed in outputs/notes/stage7_decisions.md before counting): take the first sample at which the
    magnitude waveform reaches its maximum, the same convention peak_pos_frac uses. The event counts if Z is negative
    at that sample and its absolute value is at least as large as that of X and of Y there. A tie between Z and another
    axis counts for Z, because the 0.19 g amplitude step makes exact ties possible. The rule is anchored to the peak
    because Z sits below zero even at rest, so "Z goes negative somewhere" would count the resting offset.
    """
    x = np.asarray(events["x"], dtype=float)
    y = np.asarray(events["y"], dtype=float)
    z = np.asarray(events["z"], dtype=float)

    peak = np.argmax(magnitude({"x": x, "y": y, "z": z}), axis=1)
    rows = np.arange(z.shape[0])
    x_at, y_at, z_at = x[rows, peak], y[rows, peak], z[rows, peak]

    return (z_at < 0) & (np.abs(z_at) >= np.abs(x_at)) & (np.abs(z_at) >= np.abs(y_at))


def resting_z_medians(events, n_edge=5):
    """Return the median of Z over the first and over the last `n_edge` samples of every event, as (start, end) in g.

    Convention: these edge samples are the closest thing in a triggered record to the sensor at rest. The two medians
    are printed beside the Z-dip count so that the resting offset the counting rule is designed around is checked on
    every run rather than assumed.
    """
    z = np.asarray(events["z"], dtype=float)
    if not 1 <= n_edge <= z.shape[1] // 2:
        raise ValueError(f"n_edge must be between 1 and half the event length, got {n_edge}")
    return float(np.median(z[:, :n_edge])), float(np.median(z[:, -n_edge:]))
