import datetime
import numpy as np
import pandas as pd
import pytest
from shockshape.config import SENSORS
from shockshape.features import load_waveforms
from shockshape.labels import load_label_quantity, median_split, no_information_rate, event_dates

DOCUMENTED_SPLIT = {
    "top":    (8.830, 13, 12, 1, 0.52),
    "bottom": (5.410, 25, 25, 0, 0.50),
}

DOCUMENTED_DATES = {
    "top":    (8, 8),
    "bottom": (13, 10),
}

EXPORT_START = datetime.date(2026, 3, 31)
EXPORT_END = datetime.date(2026, 6, 30)


@pytest.fixture(params=SENSORS, ids=lambda s: s.name)
def sensor(request):
    return request.param


@pytest.fixture
def quantity(sensor):
    return load_label_quantity(sensor)


@pytest.fixture
def dates(sensor):
    return event_dates(load_waveforms(sensor))


def test_label_quantity_has_one_value_per_event(sensor, quantity):
    assert quantity.shape == (sensor.n_events,)


def test_label_quantity_has_no_nan(quantity):
    assert not np.isnan(quantity).any()


def test_every_logged_event_cleared_the_two_g_trigger(quantity):
    assert (quantity >= 2.0).all()


def test_odd_array_ties_on_its_middle_value():
    y, cut, n_ties = median_split([1.0, 2.0, 3.0, 4.0, 5.0])
    assert cut == 3.0
    assert n_ties == 1
    assert list(y) == [0, 0, 0, 1, 1]


def test_tie_high_moves_only_the_tied_event():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    low, _, _ = median_split(values, tie="low")
    high, _, _ = median_split(values, tie="high")
    assert list(low) == [0, 0, 0, 1, 1]
    assert list(high) == [0, 0, 1, 1, 1]
    assert int((low != high).sum()) == 1


def test_even_array_with_no_tie_splits_in_half():
    y, cut, n_ties = median_split([1.0, 2.0, 3.0, 4.0])
    assert cut == 2.5
    assert n_ties == 0
    assert list(y) == [0, 0, 1, 1]


def test_unknown_tie_rule_raises():
    with pytest.raises(ValueError):
        median_split([1.0, 2.0, 3.0], tie="middle")


def test_labels_are_only_zero_and_one(quantity):
    y, _, _ = median_split(quantity)
    assert np.isin(y, [0, 1]).all()


def test_split_of_real_data_matches_the_documented_counts(sensor, quantity):
    cut_g, n_low, n_high, n_ties, _ = DOCUMENTED_SPLIT[sensor.name]
    y, cut, ties = median_split(quantity)
    assert np.isclose(cut, cut_g, atol=5e-4)
    assert int((y == 0).sum()) == n_low
    assert int((y == 1).sum()) == n_high
    assert ties == n_ties


def test_pooled_split_matches_the_documented_counts():
    values = np.concatenate([load_label_quantity(s) for s in SENSORS])
    y, cut, n_ties = median_split(values)
    assert len(values) == 75
    assert np.isclose(cut, 6.080, atol=5e-4)
    assert int((y == 0).sum()) == 38
    assert int((y == 1).sum()) == 37
    assert n_ties == 1


def test_no_information_rate_of_a_constant_vector_is_one():
    assert no_information_rate([0, 0, 0, 0]) == 1.0


def test_no_information_rate_of_a_balanced_vector_is_a_half():
    assert no_information_rate([0, 0, 1, 1]) == 0.5


def test_no_information_rate_of_real_data_matches_the_documented_floor(sensor, quantity):
    _, _, _, _, floor = DOCUMENTED_SPLIT[sensor.name]
    y, _, _ = median_split(quantity)
    assert no_information_rate(y) == pytest.approx(floor, abs=5e-3)
    assert no_information_rate(y) >= 0.5



def test_one_date_per_event(sensor, dates):
    assert len(dates) == sensor.n_events


def test_dates_carry_no_time_of_day(dates):
    assert all(isinstance(day, datetime.date) and not isinstance(day, datetime.datetime) for day in dates)


def test_dates_fall_inside_the_export_window(dates):
    assert all(EXPORT_START <= day <= EXPORT_END for day in dates)


def test_dates_are_in_chronological_order(dates):
    assert list(dates) == sorted(dates)


def test_date_distribution_matches_the_documented_counts(sensor, dates):
    n_dates, largest_cluster = DOCUMENTED_DATES[sensor.name]
    counts = pd.Series(dates).value_counts()
    assert len(counts) == n_dates
    assert int(counts.max()) == largest_cluster
