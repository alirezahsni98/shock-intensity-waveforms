import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from shockshape.config import N_SAMPLES
from shockshape.parse import magnitude


def load_waveforms(sensor):
    """Load the Stage 1 waveforms saved at outputs/waveforms/{sensor.name}.npz into the same dict shape parse_sensor returns.

    Convention: the path is relative, so this must be run from the project root.
    """
    with np.load(f"outputs/waveforms/{sensor.name}.npz") as f:
        return {
            "sensor": sensor.name,
            "t": f["t"],
            "x": f["x"],
            "y": f["y"],
            "z": f["z"],
            "fs": float(f["fs"]),
        }


#crest_factor

def time_domain_features(events):
    """Compute 9 time-domain features per event from x, y, z and the magnitude waveform; one DataFrame row per event, in event order.

    Conventions: kurtosis is Fisher (excess) and kurtosis/skew use bias=True; peak_pos_frac divides by N_SAMPLES - 1 so the
    last sample maps to 1.0; frac_above_half_peak is relative to half the peak magnitude, not peak-to-peak.
    Full reasoning in outputs/notes/stage2_decisions.md.
    """
    x, y, z = events["x"], events["y"], events["z"]
    mag = magnitude(events)

    peak = mag.max(axis=1)
    rms = np.sqrt(np.mean(mag ** 2, axis=1))
    crest_factor = peak / rms
    kurtosis_mag = kurtosis(mag, axis=1, fisher=True, bias=True)
    skew_mag = skew(mag, axis=1, bias=True)

    peak_idx = np.argmax(mag, axis=1)
    peak_pos_frac = peak_idx / (N_SAMPLES - 1)
    half_peak = peak[:, None] / 2.0
    frac_above_half_peak = np.mean(mag > half_peak, axis=1)
    energy_x = np.sum(x ** 2, axis=1)
    energy_y = np.sum(y ** 2, axis=1)
    energy_z = np.sum(z ** 2, axis=1)
    energy_total = energy_x + energy_y + energy_z
    x_energy_share = energy_x / energy_total
    y_energy_share = energy_y / energy_total
    z_energy_share = energy_z / energy_total

    z_neg_share = np.mean(z < 0, axis=1)

    return pd.DataFrame({
        "crest_factor": crest_factor,
        "kurtosis_mag": kurtosis_mag,
        "skew_mag": skew_mag,
        "peak_pos_frac": peak_pos_frac,
        "frac_above_half_peak": frac_above_half_peak,
        "x_energy_share": x_energy_share,
        "y_energy_share": y_energy_share,
        "z_energy_share": z_energy_share,
        "z_neg_share": z_neg_share,
    })