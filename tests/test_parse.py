import numpy as np
import pytest
from shockshape.config import SENSORS, LABEL_VECSUM, N_SAMPLES
from shockshape.io_excel import read_sheet
from shockshape.parse import parse_sensor, magnitude, block_shocks_row_refs


@pytest.fixture(params=SENSORS, ids=lambda s: s.name)
def sensor(request):
    return request.param


@pytest.fixture
def events(sensor):
    return parse_sensor(sensor)


def test_event_count(sensor, events):
    assert events["x"].shape == (sensor.n_events, N_SAMPLES)


def test_no_nan(events):
    for axis in ("x", "y", "z"):
        assert not np.isnan(events[axis]).any()


def test_sampling_rate_is_derived(sensor, events):
    assert events["fs"] == pytest.approx(sensor.fs_expected)


def test_correct_file_loaded(sensor):
    shocks = read_sheet(sensor, "shocks", header=0)
    assert len(shocks) == sensor.n_events


def test_alignment_gate(sensor, events):
    peak = magnitude(events).max(axis=1)
    logged = read_sheet(sensor, "shocks", header=0)[LABEL_VECSUM].to_numpy(float)
    assert np.corrcoef(peak, logged)[0, 1] > 0.999
    assert np.max(np.abs(peak - logged)) < 0.05


def test_hyperlink_row_matches_block_order(sensor):
    refs = block_shocks_row_refs(sensor)
    expected = list(range(2, 2 + sensor.n_events))
    assert refs == expected