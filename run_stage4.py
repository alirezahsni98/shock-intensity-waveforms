from pathlib import Path
import numpy as np
import pandas as pd
from shockshape.config import SENSORS
from shockshape.features import load_waveforms
from shockshape.labels import load_label_quantity, median_split, no_information_rate, event_dates
from shockshape.screen import (
    spearman_screen,
    benjamini_hochberg,
    bonferroni,
    pairwise_spearman,
    pair_table,
)
from shockshape.figures import redundancy_heatmap

ALPHA = 0.05
REDUNDANCY_THRESHOLD = 0.9
DATASETS = ("top", "bottom", "pooled")

EXPECTED_SPLIT = {
    "top":    (8.830, 13, 12, 1),
    "bottom": (5.410, 25, 25, 0),
    "pooled": (6.080, 38, 37, 1),
}

DOCUMENTED_POOLED_RHO = {
    "crest_factor": 0.912,
    "skew_mag": 0.748,
    "frac_above_half_peak": -0.737,
    "kurtosis_mag": 0.720,
    "spectral_entropy": 0.646,
    "spectral_centroid": 0.432,
    "peak_pos_frac": -0.197,
    "z_neg_share": -0.193,
    "dom_freq_hz": -0.153,
    "z_energy_share": -0.115,
    "y_energy_share": 0.103,
    "x_energy_share": -0.053,
}

quantity = {}
labels = {}
dates = {}
sensor_column = []
summary_rows = []

for sensor in SENSORS:
    values = load_label_quantity(sensor)
    assert len(values) == sensor.n_events, f"{sensor.name}: {len(values)} rows, expected {sensor.n_events}"
    quantity[sensor.name] = values

    sensor_dates = event_dates(load_waveforms(sensor))
    assert len(sensor_dates) == sensor.n_events, f"{sensor.name}: {len(sensor_dates)} timestamps, expected {sensor.n_events}"
    dates[sensor.name] = sensor_dates

    sensor_column.extend([sensor.name] * sensor.n_events)

quantity["pooled"] = np.concatenate([quantity[sensor.name] for sensor in SENSORS])
dates["pooled"] = np.concatenate([dates[sensor.name] for sensor in SENSORS])

for name, values in quantity.items():
    y, cut, n_ties = median_split(values, tie="low")
    labels[name] = y

    n_low = int((y == 0).sum())
    n_high = int((y == 1).sum())
    expected_cut, expected_low, expected_high, expected_ties = EXPECTED_SPLIT[name]

    assert np.isclose(cut, expected_cut, atol=5e-4), f"{name}: median is {cut}, expected {expected_cut}"
    assert (n_low, n_high) == (expected_low, expected_high), f"{name}: split is {n_low}/{n_high}, expected {expected_low}/{expected_high}"
    assert n_ties == expected_ties, f"{name}: {n_ties} events sit exactly on the median, expected {expected_ties}"
    assert n_low + n_high == len(values)

    nir = no_information_rate(y)
    assert nir >= 0.5, f"{name}: no-information rate {nir} is below 0.5, which is impossible for two classes"

    date_counts = pd.Series(dates[name]).value_counts()

    summary_rows.append({
        "dataset": name,
        "n": len(values),
        "median_cut_g": cut,
        "n_low": n_low,
        "n_high": n_high,
        "n_ties": n_ties,
        "no_information_rate": nir,
        "min_g": float(values.min()),
        "max_g": float(values.max()),
        "n_dates": int(len(date_counts)),
        "largest_date_cluster": int(date_counts.max()),
    })

    print(f"{name:7s} n = {len(values):3d}  median = {cut:.3f} g  range = {values.min():.2f} to {values.max():.2f} g  low/high = {n_low}/{n_high}  ties = {n_ties}  floor = {100 * nir:.1f} %")

per_event = pd.DataFrame({
    "sensor": sensor_column,
    "date": dates["pooled"],
    "vecsum_g": quantity["pooled"],
    "y_sensor": np.concatenate([labels[sensor.name] for sensor in SENSORS]),
    "y_pooled": labels["pooled"],
})

features = pd.read_csv("outputs/features/features_75x12.csv")
assert len(features) == len(per_event), f"feature matrix has {len(features)} rows, labels have {len(per_event)}"
assert (features["sensor"].to_numpy() == per_event["sensor"].to_numpy()).all(), "sensor column order differs between the feature matrix and the labels"

per_event.to_csv("outputs/features/labels_75.csv", index=False)
pd.DataFrame(summary_rows).to_csv("outputs/features/label_summary.csv", index=False)

print()
print(f"saved outputs/features/labels_75.csv: {per_event.shape}")
print(f"saved outputs/features/label_summary.csv: {len(summary_rows)} rows")
flips = per_event[per_event["y_sensor"] != per_event["y_pooled"]]
print()
print(f"events whose class differs between their own sensor's cut and the pooled cut: {len(flips)}")
print(flips.to_string())

print()
print("Event dates, which are the groups the Stage 5 group-aware cross-validation will use:")
for name in DATASETS:
    counts = pd.Series(dates[name]).value_counts()
    print(f"  {name:7s} {len(dates[name]):3d} events on {len(counts):3d} distinct dates, largest cluster {int(counts.max()):3d}, median events per date {counts.median():.1f}")

top_dates = set(dates["top"])
bottom_dates = set(dates["bottom"])
print(f"  dates on which both sensors logged at least one event: {len(top_dates & bottom_dates)} of {len(top_dates | bottom_dates)} distinct dates overall")

print()
print("Events per date and sensor:")
print(per_event.groupby(["sensor", "date"]).size().to_string())

FEATURE_COLUMNS = [column for column in features.columns if column != "sensor"]
assert len(FEATURE_COLUMNS) == 12, f"expected 12 feature columns, found {len(FEATURE_COLUMNS)}"


def dataset_mask(name):
    """Boolean mask over the 75 rows selecting one sensor, or all of them for the pooled dataset."""
    if name == "pooled":
        return np.ones(len(features), dtype=bool)
    return (features["sensor"] == name).to_numpy()


screen_frames = []
for name in DATASETS:
    mask = dataset_mask(name)

    table = spearman_screen(features.loc[mask, FEATURE_COLUMNS], per_event.loc[mask, "vecsum_g"])
    table["p_bh"] = benjamini_hochberg(table["p_raw"])
    table["p_bonferroni"] = bonferroni(table["p_raw"])
    table["significant_bh"] = table["p_bh"] <= ALPHA

    table = table.reindex(table["spearman_rho"].abs().sort_values(ascending=False).index)
    table.insert(0, "dataset", name)
    table.insert(1, "n", int(mask.sum()))
    screen_frames.append(table)

screen = pd.concat(screen_frames, ignore_index=True)

assert (screen["p_bh"] >= screen["p_raw"] - 1e-12).all(), "an adjusted p-value came out below its raw value"
assert (screen["p_bh"] <= screen["p_bonferroni"] + 1e-12).all(), "a Benjamini-Hochberg value exceeded its Bonferroni value"

pooled_screen = screen[screen["dataset"] == "pooled"].copy()
pooled_screen["documented_rho"] = pooled_screen["feature"].map(DOCUMENTED_POOLED_RHO)
assert not pooled_screen["documented_rho"].isna().any(), "a feature name has no entry in DOCUMENTED_POOLED_RHO"

disagreeing = pooled_screen.loc[pooled_screen["spearman_rho"].round(3) != pooled_screen["documented_rho"], "feature"].tolist()
assert disagreeing == ["z_neg_share"], f"expected only z_neg_share to differ from the knowledge base, got {disagreeing}"

screen.to_csv("outputs/features/feature_screen.csv", index=False)

print()
print(f"saved outputs/features/feature_screen.csv: {screen.shape}")
print()
print("Spearman rho against the label quantity, with corrected p-values:")
print(screen.round(4).to_string(index=False))

print()
print(f"Features significant at alpha = {ALPHA}, before and after correcting for {len(FEATURE_COLUMNS)} tests:")
for name in DATASETS:
    block = screen[screen["dataset"] == name]
    n_raw = int((block["p_raw"] <= ALPHA).sum())
    n_bh = int(block["significant_bh"].sum())
    n_bonf = int((block["p_bonferroni"] <= ALPHA).sum())
    lost = block.loc[(block["p_raw"] <= ALPHA) & (~block["significant_bh"]), "feature"].tolist()
    print(f"  {name:7s} raw {n_raw:2d}   BH {n_bh:2d}   Bonferroni {n_bonf:2d}   dropped by BH: {lost}")

n_pairs = len(FEATURE_COLUMNS) * (len(FEATURE_COLUMNS) - 1) // 2
redundancy_frames = []
matrices = {}
sizes = {}

print()
print(f"Pairwise Spearman between features, {n_pairs} pairs per dataset, flagged at |rho| >= {REDUNDANCY_THRESHOLD}:")

for name in DATASETS:
    mask = dataset_mask(name)
    correlations = pairwise_spearman(features.loc[mask, FEATURE_COLUMNS])

    matrix = correlations.to_numpy()
    assert np.allclose(np.diag(matrix), 1.0), f"{name}: the correlation matrix diagonal is not 1"
    assert np.allclose(matrix, matrix.T), f"{name}: the correlation matrix is not symmetric"

    matrices[name] = correlations
    sizes[name] = int(mask.sum())

    pairs = pair_table(correlations, REDUNDANCY_THRESHOLD)
    assert len(pairs) == n_pairs, f"{name}: {len(pairs)} pairs, expected {n_pairs}"
    pairs.insert(0, "dataset", name)
    redundancy_frames.append(pairs)

    flagged = pairs[pairs["redundant"]]
    flagged = flagged.reindex(flagged["spearman_rho"].abs().sort_values(ascending=False).index)

    print()
    print(f"  {name} (n = {sizes[name]}): {len(flagged)} of {n_pairs} pairs flagged as redundant")
    print(flagged[["feature_a", "feature_b", "spearman_rho"]].round(4).to_string(index=False))

redundancy = pd.concat(redundancy_frames, ignore_index=True)
redundancy.to_csv("outputs/features/feature_redundancy.csv", index=False)

Path("outputs/figures").mkdir(parents=True, exist_ok=True)
heatmap_path = "outputs/figures/feature_redundancy_heatmap.png"
redundancy_heatmap(matrices, sizes, REDUNDANCY_THRESHOLD, heatmap_path)

print()
print(f"saved outputs/features/feature_redundancy.csv: {redundancy.shape}")
print(f"saved {heatmap_path}")
