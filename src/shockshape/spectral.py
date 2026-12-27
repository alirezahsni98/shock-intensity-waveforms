import numpy as np
import pandas as pd
from scipy.signal import get_window
from scipy.stats import entropy, spearmanr
from shockshape.config import N_SAMPLES
from shockshape.parse import magnitude


def frequency_axis(fs, n_samples=N_SAMPLES):
    """Return the frequency in Hz of every rfft bin, from 0 Hz (DC) up to the Nyquist frequency fs / 2.

    Convention: bin k sits at k * fs / n_samples, so neighbouring bins are delta_f = fs / n_samples apart.
    """
    return np.fft.rfftfreq(n_samples, d=1.0 / fs)


def frequency_limits(fs, n_samples=N_SAMPLES):
    """Return (delta_f, nyquist) in Hz: the frequency resolution fs / n_samples and the ceiling fs / 2.

    Both are reportable limitations of a 40-sample window; see outputs/notes/stage3_decisions.md.
    """
    return fs / n_samples, fs / 2.0


def normalised_spectrum(waves, fs, window="boxcar", spectrum="power"):
    """Turn each row of `waves` into a normalised one-sided spectrum with the DC bin dropped; returns (freqs_hz, p).

    Steps per row: subtract the mean, multiply by the window, rfft, take |.|**2 ("power") or |.| ("amplitude"),
    drop bin 0, divide by the sum so each row of p adds up to 1. "boxcar" is the rectangular window.
    Full reasoning in outputs/notes/stage3_decisions.md.
    """
    waves = np.asarray(waves, dtype=float)
    n_samples = waves.shape[1]

    zero_mean = waves - waves.mean(axis=1, keepdims=True)
    win = get_window(window, n_samples)
    coefficients = np.fft.rfft(zero_mean * win, axis=1)
    amplitude = np.abs(coefficients)

    if spectrum == "power":
        s = amplitude ** 2
    elif spectrum == "amplitude":
        s = amplitude
    else:
        raise ValueError(f"spectrum must be 'power' or 'amplitude', got {spectrum!r}")

    s = s[:, 1:]
    freqs = frequency_axis(fs, n_samples)[1:]
    p = s / s.sum(axis=1, keepdims=True)
    return freqs, p


def spectral_features(events, window="boxcar", spectrum="power"):
    """Compute dom_freq_hz, spectral_centroid and spectral_entropy of the magnitude waveform; one DataFrame row per event.

    Conventions: power spectrum, DC bin dropped, entropy in log base 2 divided by log2(number of bins) so it lies in [0, 1].
    Full reasoning in outputs/notes/stage3_decisions.md.
    """
    freqs, p = normalised_spectrum(magnitude(events), events["fs"], window, spectrum)

    dom_freq_hz = freqs[np.argmax(p, axis=1)]
    spectral_centroid = np.sum(p * freqs, axis=1)
    spectral_entropy = entropy(p, base=2, axis=1) / np.log2(p.shape[1])

    return pd.DataFrame({
        "dom_freq_hz": dom_freq_hz,
        "spectral_centroid": spectral_centroid,
        "spectral_entropy": spectral_entropy,
    })


def compare_tables(reference, variant):
    """Compare two feature tables with the same columns (for example rectangular vs Hann window); returns one row per feature.

    Columns: median and max absolute change, median relative change (%), how many events moved at all, and the
    Spearman rank correlation between the two versions (1.0 means the ordering of events is unchanged, which is
    what Stage 4 screens on).
    """
    rows = []
    for column in reference.columns:
        change = (variant[column] - reference[column]).abs()
        relative_pct = 100.0 * change / reference[column].abs()
        rows.append({
            "feature": column,
            "median_abs_change": change.median(),
            "max_abs_change": change.max(),
            "median_rel_change_pct": relative_pct.median(),
            "n_events_changed": int((change > 1e-9).sum()),
            "spearman_rho": spearmanr(reference[column], variant[column]).statistic,
        })
    return pd.DataFrame(rows)
