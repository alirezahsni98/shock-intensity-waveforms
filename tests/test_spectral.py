import numpy as np
import pytest
from scipy.signal import get_window
from shockshape.config import SENSORS, N_SAMPLES
from shockshape.parse import magnitude
from shockshape.features import load_waveforms
from shockshape.spectral import (
    frequency_axis,
    frequency_limits,
    normalised_spectrum,
    spectral_features,
    compare_tables,
)


@pytest.fixture(params=SENSORS, ids=lambda s: s.name)
def sensor(request):
    return request.param


@pytest.fixture
def events(sensor):
    return load_waveforms(sensor)


@pytest.fixture
def features(events):
    return spectral_features(events)


@pytest.mark.parametrize("fs, delta_f, nyquist", [(100.0, 2.5, 50.0), (200.0, 5.0, 100.0)])
def test_frequency_limits(fs, delta_f, nyquist):
    assert frequency_limits(fs) == (delta_f, nyquist)


def test_frequency_axis_runs_from_dc_to_nyquist(events):
    freqs = frequency_axis(events["fs"])
    assert len(freqs) == N_SAMPLES // 2 + 1
    assert freqs[0] == 0.0
    assert np.isclose(freqs[-1], events["fs"] / 2)


def test_dft_matches_manual_definition(events):
    w = magnitude(events)[0]
    w = w - w.mean()
    n = np.arange(N_SAMPLES)
    manual = np.array([np.sum(w * np.exp(-2j * np.pi * k * n / N_SAMPLES))
                       for k in range(N_SAMPLES // 2 + 1)])
    assert np.allclose(manual, np.fft.rfft(w), atol=1e-10)


def test_scipy_hann_is_the_periodic_variant():
    win = get_window("hann", N_SAMPLES)
    assert win[0] == 0.0
    assert win[-1] > 0.0


@pytest.mark.parametrize("fs, f", [(100.0, 10.0), (200.0, 20.0)])
def test_sine_on_a_bin_lands_in_that_bin_with_no_leakage(fs, f):
    t = np.arange(N_SAMPLES) / fs
    waves = (5.0 + np.sin(2 * np.pi * f * t))[None, :]
    freqs, p = normalised_spectrum(waves, fs)
    assert np.isclose(freqs[np.argmax(p)], f)
    assert p.max() > 1 - 1e-9


def test_off_bin_sine_leaks_less_with_hann_than_rectangular():
    fs, f = 100.0, 11.25
    t = np.arange(N_SAMPLES) / fs
    waves = (5.0 + np.sin(2 * np.pi * f * t))[None, :]
    _, p_rect = normalised_spectrum(waves, fs, window="boxcar")
    _, p_hann = normalised_spectrum(waves, fs, window="hann")
    far_rect = p_rect[:, 7:].sum()
    far_hann = p_hann[:, 7:].sum()
    assert far_rect > 10 * far_hann


def test_dc_offset_is_ignored():
    rng = np.random.default_rng(0)
    waves = rng.random((3, N_SAMPLES))
    _, p_plain = normalised_spectrum(waves, 100.0)
    _, p_shifted = normalised_spectrum(waves + 3.0, 100.0)
    assert np.allclose(p_plain, p_shifted, atol=1e-12)


def test_spectrum_rows_sum_to_one_and_dc_bin_is_dropped(events):
    freqs, p = normalised_spectrum(magnitude(events), events["fs"])
    assert p.shape == (events["x"].shape[0], N_SAMPLES // 2)
    assert freqs[0] > 0.0
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-12)


def test_flat_spectrum_has_entropy_one():
    impulse = np.zeros((1, N_SAMPLES))
    impulse[0, 0] = 1.0
    events = {"x": impulse, "y": np.zeros_like(impulse), "z": np.zeros_like(impulse), "fs": 100.0}
    result = spectral_features(events)
    assert np.isclose(result["spectral_entropy"].iloc[0], 1.0, atol=1e-12)


def test_entropy_matches_manual_formula(events):
    _, p = normalised_spectrum(magnitude(events), events["fs"])
    q = p[0]
    manual = -np.sum(q * np.log2(q)) / np.log2(len(q))
    assert np.isclose(manual, spectral_features(events)["spectral_entropy"].iloc[0], atol=1e-12)


def test_spectral_feature_matrix_shape(sensor, features):
    assert features.shape == (sensor.n_events, 3)


def test_no_nan_in_spectral_features(features):
    assert not features.isna().any().any()


def test_dom_freq_is_not_zero_hz_for_every_event(events, features):
    delta_f, _ = frequency_limits(events["fs"])
    assert (features["dom_freq_hz"] >= delta_f).all()
    assert (features["dom_freq_hz"] > 0).any()


def test_spectral_features_stay_inside_their_bounds(events, features):
    delta_f, nyquist = frequency_limits(events["fs"])
    assert features["spectral_entropy"].between(0.0, 1.0).all()
    assert features["spectral_centroid"].between(delta_f, nyquist).all()
    assert features["dom_freq_hz"].between(delta_f, nyquist).all()


def test_compare_tables_of_identical_tables_shows_no_change(features):
    table = compare_tables(features, features)
    assert (table["median_abs_change"] == 0).all()
    assert np.allclose(table["spearman_rho"], 1.0)
    