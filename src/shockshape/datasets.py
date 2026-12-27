"""Load the Stage 4 outputs as a design matrix for Stage 5.

Written 22 September 2026. This module is the single place Stage 5 turns the
two Stage 4 CSVs into the feature matrix, label vector and group vector that
scikit-learn needs. It re-checks on every call that the features and the labels
still describe the same events in the same order, so that an alignment failure
surfaces here rather than as an unexplained accuracy.

The group vector is the event date, for every dataset including the pooled one.
The two sensors share exactly one date, 19 June 2026. They rode in two different
cars, so their events that day do not
share a trip, but grouping by date alone still keeps all twelve in one group,
which is the more conservative choice. (Corrected 1 October 2026: the earlier
text said both sensors were on the same journey that day.)
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

FEATURES_PATH = Path("outputs/features/features_75x12.csv")
LABELS_PATH = Path("outputs/features/labels_75.csv")

FEATURE_COLUMNS = [
    "crest_factor",
    "kurtosis_mag",
    "skew_mag",
    "peak_pos_frac",
    "frac_above_half_peak",
    "x_energy_share",
    "y_energy_share",
    "z_energy_share",
    "z_neg_share",
    "dom_freq_hz",
    "spectral_centroid",
    "spectral_entropy",
]

AMPLITUDE_PROXY = "crest_factor"
STRICT_FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c != AMPLITUDE_PROXY]

LABEL_COLUMNS = ["sensor", "date", "vecsum_g", "y_sensor", "y_pooled"]

DATASETS = ("top", "bottom", "pooled")
FEATURE_SETS = ("full", "strict")

EXPECTED_ROWS = {"top": 25, "bottom": 50, "pooled": 75}


class Design(NamedTuple):
    """One dataset and feature set, ready to hand to scikit-learn."""

    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    dataset: str
    feature_set: str
    label_column: str

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_groups(self) -> int:
        return int(np.unique(self.groups).size)

    @property
    def class_counts(self) -> np.ndarray:
        return np.bincount(self.y, minlength=2)

    @property
    def no_information_rate(self) -> float:
        counts = self.class_counts
        return float(counts.max() / counts.sum())

    def describe(self) -> str:
        counts = self.class_counts
        return (
            f"{self.dataset}/{self.feature_set}: "
            f"n={self.n_samples}, features={self.n_features}, "
            f"low={counts[0]}, high={counts[1]}, "
            f"floor={self.no_information_rate:.3f}, "
            f"groups={self.n_groups}, "
            f"label={self.label_column}"
        )


def load_tables(features_path=FEATURES_PATH, labels_path=LABELS_PATH):
    """Read both CSVs and check they still describe the same 75 events."""
    features_path = Path(features_path)
    labels_path = Path(labels_path)

    if not features_path.exists():
        raise FileNotFoundError(
            f"{features_path} not found. Scripts must be run from the project root."
        )
    if not labels_path.exists():
        raise FileNotFoundError(
            f"{labels_path} not found. Scripts must be run from the project root."
        )

    features = pd.read_csv(features_path)
    labels = pd.read_csv(labels_path)

    expected_feature_columns = ["sensor"] + FEATURE_COLUMNS
    if list(features.columns) != expected_feature_columns:
        raise ValueError(
            f"{features_path} columns changed.\n"
            f"expected: {expected_feature_columns}\n"
            f"found:    {list(features.columns)}"
        )
    if list(labels.columns) != LABEL_COLUMNS:
        raise ValueError(
            f"{labels_path} columns changed.\n"
            f"expected: {LABEL_COLUMNS}\n"
            f"found:    {list(labels.columns)}"
        )

    if len(features) != 75 or len(labels) != 75:
        raise ValueError(
            f"expected 75 rows in each file, found {len(features)} and {len(labels)}"
        )

    if not features["sensor"].equals(labels["sensor"]):
        raise ValueError(
            "the sensor column of the features file does not match the labels file "
            "row for row, so the two are not describing the same events"
        )

    if features[FEATURE_COLUMNS].isna().to_numpy().any():
        raise ValueError(f"{features_path} contains missing values")
    if labels[["y_sensor", "y_pooled", "vecsum_g"]].isna().to_numpy().any():
        raise ValueError(f"{labels_path} contains missing values")

    if not set(np.unique(labels["y_sensor"])) <= {0, 1}:
        raise ValueError("y_sensor contains values other than 0 and 1")
    if not set(np.unique(labels["y_pooled"])) <= {0, 1}:
        raise ValueError("y_pooled contains values other than 0 and 1")

    return features, labels


def load_design(
    dataset="bottom",
    feature_set="full",
    features_path=FEATURES_PATH,
    labels_path=LABELS_PATH,
) -> Design:
    """Return one dataset and feature set as a Design, grouped by event date."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")

    features, labels = load_tables(features_path, labels_path)

    if dataset == "pooled":
        mask = np.ones(len(labels), dtype=bool)
        label_column = "y_pooled"
    else:
        mask = (labels["sensor"] == dataset).to_numpy(dtype=bool)
        label_column = "y_sensor"

    columns = FEATURE_COLUMNS if feature_set == "full" else STRICT_FEATURE_COLUMNS

    X = features.loc[mask, columns].reset_index(drop=True)
    y = labels.loc[mask, label_column].to_numpy(dtype=int)
    groups = labels.loc[mask, "date"].to_numpy(dtype=str)

    if len(X) != EXPECTED_ROWS[dataset]:
        raise ValueError(
            f"expected {EXPECTED_ROWS[dataset]} rows for {dataset}, selected {len(X)}"
        )
    if not (len(X) == len(y) == len(groups)):
        raise ValueError("X, y and groups came out with different lengths")

    return Design(
        X=X,
        y=y,
        groups=groups,
        dataset=dataset,
        feature_set=feature_set,
        label_column=label_column,
    )
