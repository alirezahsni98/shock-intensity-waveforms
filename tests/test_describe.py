import math

import numpy as np
import pytest
from shockshape.config import N_SAMPLES, SENSORS
from shockshape.describe import resting_z_medians, z_dip_at_peak
from shockshape.features import load_waveforms


def one_event(hits, rest_z=0.0):
    """Build a single quiet event with a resting Z offset and the given {sample: (x, y, z)} values placed on top."""
    x = np.zeros((1, N_SAMPLES))
    y = np.zeros((1, N_SAMPLES))
    z = np.full((1, N_SAMPLES), rest_z)
    for sample, (hx, hy, hz) in hits.items():
        x[0, sample], y[0, sample], z[0, sample] = hx, hy, hz
    return {"x": x, "y": y, "z": z}


def test_downward_z_hit_counts():
    assert z_dip_at_peak(one_event({12: (1.0, 0.5, -6.0)}))[0]


def test_upward_z_hit_does_not_count():
    assert not z_dip_at_peak(one_event({12: (1.0, 0.5, 6.0)}))[0]


def test_negative_z_that_is_not_the_largest_axis_does_not_count():
    assert not z_dip_at_peak(one_event({12: (6.0, 0.5, -2.0)}))[0]


def test_resting_offset_alone_does_not_count():
    event = one_event({12: (6.0, 0.0, -0.8)}, rest_z=-0.8)
    assert np.all(event["z"] < 0)
    assert not z_dip_at_peak(event)[0]


def test_tie_between_z_and_another_axis_counts_for_z():
    assert z_dip_at_peak(one_event({12: (4.0, 1.0, -4.0)}))[0]


def test_first_of_two_equal_peaks_decides():
    event = one_event({5: (5.0, 0.0, 0.0), 20: (0.0, 0.0, -5.0)})
    assert not z_dip_at_peak(event)[0]
    event = one_event({5: (0.0, 0.0, -5.0), 20: (5.0, 0.0, 0.0)})
    assert z_dip_at_peak(event)[0]


def test_several_events_are_judged_independently():
    a = one_event({12: (1.0, 0.5, -6.0)})
    b = one_event({30: (1.0, 0.5, 6.0)})
    both = {k: np.vstack([a[k], b[k]]) for k in ("x", "y", "z")}
    assert z_dip_at_peak(both).tolist() == [True, False]


def test_resting_medians_read_the_edges_only():
    event = one_event({12: (0.0, 0.0, -9.0)}, rest_z=-0.5)
    event["z"][0, -5:] = -1.0
    assert resting_z_medians(event) == (-0.5, -1.0)


@pytest.mark.parametrize("n_edge", [0, N_SAMPLES // 2 + 1])
def test_resting_medians_reject_impossible_edges(n_edge):
    with pytest.raises(ValueError):
        resting_z_medians(one_event({}), n_edge=n_edge)


@pytest.mark.parametrize("sensor", SENSORS, ids=lambda s: s.name)
def test_real_data_matches_a_plain_loop(sensor):
    events = load_waveforms(sensor)
    result = z_dip_at_peak(events)
    assert result.shape == (sensor.n_events,)
    assert result.dtype == bool

    expected = []
    for i in range(sensor.n_events):
        mag = [math.sqrt(events["x"][i, k] ** 2 + events["y"][i, k] ** 2 + events["z"][i, k] ** 2)
               for k in range(N_SAMPLES)]
        k = mag.index(max(mag))
        zx, zy, zz = abs(events["x"][i, k]), abs(events["y"][i, k]), abs(events["z"][i, k])
        expected.append(bool(events["z"][i, k] < 0 and zz >= zx and zz >= zy))
    assert result.tolist() == expected
