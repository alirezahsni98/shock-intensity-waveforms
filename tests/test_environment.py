import numpy as np
import pandas as pd
import pytest
import shockshape.environment as environment
from shockshape.config import SENSORS
from shockshape.environment import ENV_COLUMNS, READING_STEP, break_at_gaps, find_gaps, read_environment


@pytest.fixture(scope="module", params=SENSORS, ids=lambda s: s.name)
def sensor_env(request):
    return request.param, read_environment(request.param)


def test_one_row_per_reading(sensor_env):
    sensor, env = sensor_env
    assert len(env) == sensor.n_env_rows


def test_columns_are_renamed_in_order(sensor_env):
    _, env = sensor_env
    assert list(env.columns) == list(ENV_COLUMNS.values())


def test_nothing_failed_to_convert(sensor_env):
    _, env = sensor_env
    assert not env.isna().to_numpy().any()


def test_times_strictly_increase(sensor_env):
    _, env = sensor_env
    assert env["time"].is_monotonic_increasing
    assert not env["time"].duplicated().any()


def test_most_steps_are_fifteen_minutes(sensor_env):
    _, env = sensor_env
    steps = env["time"].diff().dropna()
    assert steps.mode().iloc[0] == READING_STEP
    assert (steps == READING_STEP).mean() > 0.95


def test_renamed_header_stops_the_run(monkeypatch):
    headers = list(ENV_COLUMNS)
    headers[1] = "Temperatur (°C)"
    fake = pd.DataFrame([[pd.Timestamp("2026-04-01"), 1.0, 2.0, 3.0, 4.0]], columns=headers)
    monkeypatch.setattr(environment, "read_sheet", lambda sensor, key, header=None: fake)
    with pytest.raises(ValueError, match="headers changed"):
        read_environment(SENSORS[0])


def regular_times(n, start="2026-04-01 00:00"):
    return pd.Series(pd.date_range(start, periods=n, freq="15min"))


def test_no_gap_on_a_regular_grid():
    times = regular_times(10)
    assert find_gaps(times).empty
    new_times, new_values = break_at_gaps(times, np.arange(10.0))
    assert len(new_times) == 10
    assert not new_values.isna().any()


def test_off_grid_readings_are_not_gaps():
    times = regular_times(5).tolist()
    times.insert(2, times[1] + pd.Timedelta(minutes=2))
    assert find_gaps(pd.Series(times)).empty


def test_one_gap_is_found_and_measured():
    times = pd.concat([regular_times(4), regular_times(4, start="2026-04-01 03:00")], ignore_index=True)
    gaps = find_gaps(times)
    assert len(gaps) == 1
    assert gaps["start"].iloc[0] == pd.Timestamp("2026-04-01 00:45")
    assert gaps["end"].iloc[0] == pd.Timestamp("2026-04-01 03:00")
    assert gaps["minutes"].iloc[0] == 135.0


def test_a_line_breaks_inside_the_gap():
    times = pd.concat([regular_times(4), regular_times(4, start="2026-04-01 03:00")], ignore_index=True)
    new_times, new_values = break_at_gaps(times, np.arange(8.0))
    assert len(new_times) == 9
    assert new_values.isna().sum() == 1
    gap_index = int(np.flatnonzero(new_values.isna().to_numpy())[0])
    assert new_times.iloc[gap_index - 1] < new_times.iloc[gap_index] < new_times.iloc[gap_index + 1]
    assert new_values.dropna().tolist() == list(np.arange(8.0))
