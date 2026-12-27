"""Stage 7: the figures and descriptive counts the report needs.

Written 27 September 2026. This script does one job per run, chosen on the
command line:

    python run_stage7.py shocks
    python run_stage7.py environment

The shocks job draws outputs/figures/shock_comparison.png and
outputs/figures/shock_comparison.pdf, which replace the earlier figure of the
same name drawn from the 34-event export. It also counts, for each sensor, the
events whose main hit is a downward jolt along Z, and prints the median resting
Z level that the counting rule is designed around. The counts and the resting
medians are written to outputs/results/stage7_z_dip.csv so that the report can
quote them from a committed file. The figure's design and the counting rule
were written into outputs/notes/stage7_decisions.md and committed before this
script existed.

Before drawing anything the job checks that each label belongs to the waveform
it is drawn with: the event dates in labels_75.csv must match the waveform
timestamps row for row, and each waveform's own peak magnitude must match the
logged vector sum to within 0.01 g, the Stage 1 alignment gate. The waveforms
come from outputs/waveforms/, so run_stage1.py must have been run first. Run
the script from the project root.

The environment job draws outputs/figures/environmental_factors.png and
outputs/figures/environmental_factors.pdf, which replace the earlier figure of
the same name that covered only about 2 April to 8 May. It reads temperature,
humidity, pressure and light from each sensor's Measurements sheet, breaks each
line at every gap longer than the 15-minute reading interval, and marks the
time of every shock in a strip underneath. It prints each sensor's row count,
first and last reading and every gap, and writes the same to
outputs/results/stage7_environment_summary.csv, so that the report can quote
them from a committed file. It needs the raw .xlsx files in data/ as well as
the waveforms. Its design was committed in outputs/notes/stage7_decisions.md
before this job existed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from shockshape.config import SENSORS
from shockshape.datasets import load_tables
from shockshape.describe import resting_z_medians, z_dip_at_peak
from shockshape.environment import break_at_gaps, find_gaps, read_environment
from shockshape.features import load_waveforms
from shockshape.figures import environmental_factors, shock_comparison
from shockshape.labels import event_dates
from shockshape.parse import magnitude

FIGURES_DIR = Path("outputs/figures")
RESULTS_DIR = Path("outputs/results")
ALIGNMENT_TOLERANCE_G = 0.01
N_EDGE = 5

PANEL_TITLES = {
    "top": "Top (suspended, {fs:.0f} Hz)",
    "bottom": "Bottom (on rack, {fs:.0f} Hz)",
}


def aligned_labels(sensor, events, labels):
    """Return this sensor's own-median labels after checking they belong to these waveforms, event by event."""
    rows = labels[labels["sensor"] == sensor.name]
    if len(rows) != sensor.n_events:
        raise ValueError(f"{sensor.name}: expected {sensor.n_events} label rows, found {len(rows)}")

    dates = pd.Series(event_dates(events)).astype(str).to_numpy()
    if not np.array_equal(dates, rows["date"].to_numpy(dtype=str)):
        raise ValueError(f"{sensor.name}: label dates do not match the waveform timestamps row for row")

    deviation = np.abs(magnitude(events).max(axis=1) - rows["vecsum_g"].to_numpy(dtype=float))
    if deviation.max() > ALIGNMENT_TOLERANCE_G:
        raise ValueError(
            f"{sensor.name}: peak magnitude and logged vector sum differ by up to {deviation.max():.4f} g"
        )

    print(f"{sensor.name}: labels aligned (dates match, peak vs vector sum within {deviation.max():.4f} g)")
    return rows["y_sensor"].to_numpy(dtype=int)


def run_shocks():
    _, labels = load_tables()

    panels = []
    counts = []
    for sensor in SENSORS:
        events = load_waveforms(sensor)
        y = aligned_labels(sensor, events, labels)

        dips = z_dip_at_peak(events)
        rest_start, rest_end = resting_z_medians(events, n_edge=N_EDGE)
        counts.append({
            "sensor": sensor.name,
            "n_events": sensor.n_events,
            "n_z_dip_at_peak": int(dips.sum()),
            "share_z_dip_at_peak": float(dips.mean()),
            "median_z_first_samples_g": rest_start,
            "median_z_last_samples_g": rest_end,
            "n_edge_samples": N_EDGE,
        })
        print(f"{sensor.name}: negative Z dip at the peak in {int(dips.sum())} of {sensor.n_events} events")
        print(f"{sensor.name}: median Z over the first {N_EDGE} samples {rest_start:.2f} g, "
              f"over the last {N_EDGE} samples {rest_end:.2f} g")

        panels.append({
            "title": PANEL_TITLES[sensor.name].format(fs=events["fs"]),
            "fs": events["fs"],
            "x": events["x"],
            "y": events["y"],
            "z": events["z"],
            "labels": y,
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    counts_path = RESULTS_DIR / "stage7_z_dip.csv"
    pd.DataFrame(counts).to_csv(counts_path, index=False)
    print(f"saved {counts_path}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / "shock_comparison.png"
    pdf_path = FIGURES_DIR / "shock_comparison.pdf"
    shock_comparison(panels, png_path, pdf_path)
    print(f"saved {png_path} and {pdf_path}")


ENV_QUANTITIES = ["temperature_c", "humidity_pct", "pressure_mbar", "light_lux"]


def run_environment():
    readings = {}
    shock_times = {}
    summary = []
    for sensor in SENSORS:
        env = read_environment(sensor)
        if len(env) != sensor.n_env_rows:
            raise ValueError(f"{sensor.name}: expected {sensor.n_env_rows} readings, found {len(env)}")
        if env.isna().to_numpy().any():
            raise ValueError(f"{sensor.name}: some readings failed to convert to numbers or times")
        if not env["time"].is_monotonic_increasing:
            raise ValueError(f"{sensor.name}: reading times are out of order")

        gaps = find_gaps(env["time"])
        print(f"{sensor.name}: {len(env)} readings from {env['time'].iloc[0]} to {env['time'].iloc[-1]}, "
              f"{len(gaps)} gap(s) longer than 15 minutes")
        for _, gap in gaps.iterrows():
            print(f"    {gap['start']} to {gap['end']}  ({gap['minutes']:.0f} min)")

        summary.append({
            "sensor": sensor.name,
            "n_readings": len(env),
            "first_reading": str(env["time"].iloc[0]),
            "last_reading": str(env["time"].iloc[-1]),
            "n_gaps": len(gaps),
            "gaps": "; ".join(f"{g['start']} to {g['end']}" for _, g in gaps.iterrows()),
            "longest_gap_minutes": float(gaps["minutes"].max()) if len(gaps) else 0.0,
        })

        readings[sensor.name] = {q: break_at_gaps(env["time"], env[q]) for q in ENV_QUANTITIES}
        shock_times[sensor.name] = load_waveforms(sensor)["t"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "stage7_environment_summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    print(f"saved {summary_path}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURES_DIR / "environmental_factors.png"
    pdf_path = FIGURES_DIR / "environmental_factors.pdf"
    environmental_factors(readings, shock_times, png_path, pdf_path)
    print(f"saved {png_path} and {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", choices=["shocks", "environment"])
    job = parser.parse_args().job

    if job == "shocks":
        run_shocks()
    elif job == "environment":
        run_environment()


if __name__ == "__main__":
    main()
