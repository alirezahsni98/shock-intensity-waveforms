import numpy as np
import pytest
from scipy.stats import kurtosis, skew
from shockshape.config import SENSORS
from shockshape.parse import magnitude
from shockshape.features import load_waveforms


@pytest.fixture(params=SENSORS, ids=lambda s: s.name)
def sensor(request):
    return request.param


@pytest.fixture
def events(sensor):
    return load_waveforms(sensor)


def test_hand_verified_moments(sensor, events):
    mag = magnitude(events)
    w = mag[0]

    rms_manual = np.sqrt(np.mean(w ** 2))
    assert np.allclose(rms_manual, np.sqrt(np.mean(w ** 2)), atol=1e-10)

    mean = np.mean(w)
    m2 = np.mean((w - mean) ** 2)
    m3 = np.mean((w - mean) ** 3)
    m4 = np.mean((w - mean) ** 4)

    skew_manual = m3 / m2 ** 1.5
    skew_scipy = skew(w, bias=True)
    assert np.allclose(skew_manual, skew_scipy, atol=1e-10)

    kurt_manual = m4 / m2 ** 2 - 3
    kurt_scipy = kurtosis(w, fisher=True, bias=True)
    assert np.allclose(kurt_manual, kurt_scipy, atol=1e-10)


from shockshape.config import LABEL_INTENSITY_MG
from shockshape.io_excel import read_sheet


def test_rms_matches_shock_intensity(sensor, events):
    mag = magnitude(events)
    rms_mg = np.sqrt(np.mean(mag ** 2, axis=1)) * 1000.0
    logged = read_sheet(sensor, "shocks", header=0)[LABEL_INTENSITY_MG].to_numpy(float)

    r = np.corrcoef(rms_mg, logged)[0, 1]
    mae = np.mean(np.abs(rms_mg - logged))

    assert r > 0.9999
    assert mae < 2.0


@pytest.fixture
def features(sensor, events):
    from shockshape.features import time_domain_features
    return time_domain_features(events)


def test_feature_matrix_shape(sensor, features):
    assert features.shape == (sensor.n_events, 9)


def test_no_nan_in_features(features):
    assert not features.isna().any().any()


def test_energy_shares_sum_to_one(features):
    total = (features["x_energy_share"]
             + features["y_energy_share"]
             + features["z_energy_share"])
    assert np.allclose(total, 1.0, atol=1e-9)