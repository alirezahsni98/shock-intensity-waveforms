from pathlib import Path
import pandas as pd
from shockshape.config import SENSORS
from shockshape.features import load_waveforms, time_domain_features
from shockshape.spectral import frequency_limits, spectral_features, compare_tables

EXPECTED_LIMITS = {"top": (2.5, 50.0), "bottom": (5.0, 100.0)}

matrix_frames = []
hann_frames = []
window_frames = []
spectrum_frames = []
limit_rows = []

for sensor in SENSORS:
    events = load_waveforms(sensor)
    fs = events["fs"]

    delta_f, nyquist = frequency_limits(fs)
    assert (delta_f, nyquist) == EXPECTED_LIMITS[sensor.name], f"{sensor.name}: unexpected limits {delta_f}, {nyquist}"
    limit_rows.append({"sensor": sensor.name, "fs_hz": fs, "delta_f_hz": delta_f, "nyquist_hz": nyquist})
    print(f"{sensor.name}: fs = {fs:.0f} Hz, delta_f = {delta_f} Hz, Nyquist = {nyquist} Hz")

    time_features = time_domain_features(events)
    rect = spectral_features(events, window="boxcar")
    hann = spectral_features(events, window="hann")
    amplitude = spectral_features(events, window="boxcar", spectrum="amplitude")

    assert (rect["dom_freq_hz"] > 0).any(), f"{sensor.name}: dom_freq_hz is 0 Hz everywhere; was DC dropped?"

    full = pd.concat([time_features, rect], axis=1)
    full.insert(0, "sensor", sensor.name)
    matrix_frames.append(full)

    hann_out = hann.copy()
    hann_out.insert(0, "sensor", sensor.name)
    hann_frames.append(hann_out)

    window_table = compare_tables(rect, hann)
    window_table.insert(0, "sensor", sensor.name)
    window_frames.append(window_table)

    spectrum_table = compare_tables(rect, amplitude)
    spectrum_table.insert(0, "sensor", sensor.name)
    spectrum_frames.append(spectrum_table)

matrix = pd.concat(matrix_frames, ignore_index=True)
assert matrix.shape == (75, 13), f"expected (75, 13), got {matrix.shape}"
assert matrix.drop(columns="sensor").shape[1] == 12
assert not matrix.isna().any().any()

Path("outputs/features").mkdir(parents=True, exist_ok=True)
matrix.to_csv("outputs/features/features_75x12.csv", index=False)
pd.concat(hann_frames, ignore_index=True).to_csv("outputs/features/spectral_features_hann.csv", index=False)
pd.DataFrame(limit_rows).to_csv("outputs/features/frequency_limits.csv", index=False)

window_all = pd.concat(window_frames, ignore_index=True)
window_all.to_csv("outputs/features/windowing_comparison.csv", index=False)
spectrum_all = pd.concat(spectrum_frames, ignore_index=True)
spectrum_all.to_csv("outputs/features/convention_sensitivity_power_vs_amplitude.csv", index=False)

print(f"saved feature matrix: {matrix.shape} (12 features + sensor label)")
print()
print("Rectangular vs Hann window, per sensor:")
print(window_all.round(3).to_string(index=False))
print()
print("Power vs amplitude spectrum (rectangular window), per sensor:")
print(spectrum_all.round(3).to_string(index=False))
