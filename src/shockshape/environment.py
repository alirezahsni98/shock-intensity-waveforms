"""Read the environmental readings each logger took alongside its shocks.

Written 27 September 2026 for the Stage 7 environmental figure. The Measurements
sheet holds a reading roughly every 15 minutes. Only the four environmental
columns are read; battery voltage, used capacity and the address describe the
logger rather than the conditions it was in. Nothing here feeds a model: the
readings are used only to draw the conditions, as fixed in
outputs/notes/stage7_decisions.md.
"""

import numpy as np
import pandas as pd

from shockshape.io_excel import read_sheet

ENV_COLUMNS = {
    "Measurement time (UTC+2)": "time",
    "Temperature (°C)": "temperature_c",
    "Relative humidity (%)": "humidity_pct",
    "Light (lux)": "light_lux",
    "Barometric pressure (mbar)": "pressure_mbar",
}
READING_STEP = pd.Timedelta(minutes=15)


def read_environment(sensor):
    """Return a sensor's environmental readings as a DataFrame with columns time, temperature_c, humidity_pct,
    light_lux and pressure_mbar, one row per reading in the order recorded.

    Convention: the sheet is read by position, like every other sheet in this project, and the first five headers are
    then checked against the English names this export uses, so a renamed or reordered column stops the run instead of
    being read as the wrong quantity. Values are coerced to numbers and timestamps to datetimes; the caller checks for
    anything that failed to convert.
    """
    raw = read_sheet(sensor, "measurements", header=0)
    headers = [str(h).strip() for h in raw.columns[:len(ENV_COLUMNS)]]
    if headers != list(ENV_COLUMNS):
        raise ValueError(
            f"{sensor.name}: Measurements headers changed.\n"
            f"expected: {list(ENV_COLUMNS)}\n"
            f"found:    {headers}"
        )

    env = raw.iloc[:, :len(ENV_COLUMNS)].copy()
    env.columns = list(ENV_COLUMNS.values())
    env["time"] = pd.to_datetime(env["time"], errors="coerce")
    for column in env.columns[1:]:
        env[column] = pd.to_numeric(env[column], errors="coerce")
    return env.reset_index(drop=True)


def find_gaps(times, longer_than=READING_STEP):
    """Return every interval between consecutive readings longer than `longer_than`, as a DataFrame with start, end and
    minutes.

    Convention: a gap is a step strictly longer than the 15-minute reading interval. Readings that fall between the
    regular times make some steps shorter than 15 minutes; those are not gaps.
    """
    times = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    steps = times.diff()
    after = np.flatnonzero((steps > longer_than).to_numpy())
    return pd.DataFrame({
        "start": times.iloc[after - 1].to_numpy(),
        "end": times.iloc[after].to_numpy(),
        "minutes": (steps.iloc[after].dt.total_seconds() / 60.0).to_numpy(),
    })


def break_at_gaps(times, values, longer_than=READING_STEP):
    """Return copies of `times` and `values` with a missing value inserted inside every gap, so a line drawn through
    them breaks there instead of joining across it.

    Convention: the inserted time is the midpoint of the gap and its value is NaN, which matplotlib leaves undrawn.
    """
    times = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    values = pd.Series(values, dtype=float).reset_index(drop=True)
    gaps = find_gaps(times, longer_than)
    if gaps.empty:
        return times, values

    fill_times = gaps["start"] + (gaps["end"] - gaps["start"]) / 2
    combined = pd.concat([
        pd.DataFrame({"time": times, "value": values}),
        pd.DataFrame({"time": fill_times, "value": np.nan}),
    ]).sort_values("time", kind="stable").reset_index(drop=True)
    return combined["time"], combined["value"]
