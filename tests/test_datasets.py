"""Tests for the Stage 5 loader.

Written 22 September 2026. These pin the loader against the counts recorded at
the end of Stage 4, so that a change in the upstream CSVs or in the selection
logic fails here rather than quietly changing a reported accuracy.
"""

import numpy as np
import pandas as pd
import pytest

from shockshape.datasets import (
    AMPLITUDE_PROXY,
    DATASETS,
    FEATURE_COLUMNS,
    FEATURE_SETS,
    STRICT_FEATURE_COLUMNS,
    load_design,
    load_tables,
)

DOCUMENTED_ROWS = {"top": 25, "bottom": 50, "pooled": 75}
DOCUMENTED_CLASS_COUNTS = {"top": (13, 12), "bottom": (25, 25), "pooled": (38, 37)}
DOCUMENTED_GROUPS = {"top": 8, "bottom": 13, "pooled": 20}
DOCUMENTED_FLOORS = {"top": 13 / 25, "bottom": 25 / 50, "pooled": 38 / 75}
SHARED_DATE = "2026-06-19"


def test_load_tables_returns_two_aligned_frames():
    features, labels = load_tables()
    assert len(features) == 75
    assert len(labels) == 75
    assert features["sensor"].equals(labels["sensor"])


def test_feature_columns_are_the_twelve_documented_in_order():
    features, _ = load_tables()
    assert len(FEATURE_COLUMNS) == 12
    assert list(features.columns) == ["sensor"] + FEATURE_COLUMNS


def test_strict_set_is_the_full_set_without_the_amplitude_proxy():
    assert AMPLITUDE_PROXY == "crest_factor"
    assert AMPLITUDE_PROXY not in STRICT_FEATURE_COLUMNS
    assert STRICT_FEATURE_COLUMNS == [c for c in FEATURE_COLUMNS if c != AMPLITUDE_PROXY]
    assert len(STRICT_FEATURE_COLUMNS) == 11


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
@pytest.mark.parametrize("dataset", DATASETS)
def test_shapes_match_the_documented_counts(dataset, feature_set):
    design = load_design(dataset=dataset, feature_set=feature_set)
    assert design.n_samples == DOCUMENTED_ROWS[dataset]
    assert design.n_features == (12 if feature_set == "full" else 11)
    assert len(design.y) == design.n_samples
    assert len(design.groups) == design.n_samples


@pytest.mark.parametrize("dataset", DATASETS)
def test_class_counts_match_stage_four(dataset):
    design = load_design(dataset=dataset)
    assert tuple(design.class_counts) == DOCUMENTED_CLASS_COUNTS[dataset]


@pytest.mark.parametrize("dataset", DATASETS)
def test_no_information_rate_matches_stage_four(dataset):
    design = load_design(dataset=dataset)
    assert design.no_information_rate == pytest.approx(DOCUMENTED_FLOORS[dataset])


@pytest.mark.parametrize("dataset", DATASETS)
def test_group_counts_match_the_documented_dates(dataset):
    design = load_design(dataset=dataset)
    assert design.n_groups == DOCUMENTED_GROUPS[dataset]


@pytest.mark.parametrize("dataset", DATASETS)
def test_label_column_is_per_sensor_except_when_pooled(dataset):
    design = load_design(dataset=dataset)
    assert design.label_column == ("y_pooled" if dataset == "pooled" else "y_sensor")


@pytest.mark.parametrize("dataset", DATASETS)
def test_labels_are_only_zero_and_one(dataset):
    design = load_design(dataset=dataset)
    assert set(np.unique(design.y)) <= {0, 1}


@pytest.mark.parametrize("dataset", DATASETS)
def test_no_missing_values_in_the_feature_matrix(dataset):
    design = load_design(dataset=dataset)
    assert not design.X.isna().to_numpy().any()


@pytest.mark.parametrize("dataset", ["top", "bottom"])
def test_selected_rows_are_the_rows_of_that_sensor(dataset):
    features, labels = load_tables()
    mask = (labels["sensor"] == dataset).to_numpy(dtype=bool)
    expected = features.loc[mask, FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(load_design(dataset=dataset).X, expected)


def test_strict_matrix_is_the_full_matrix_with_one_column_dropped():
    full = load_design(dataset="bottom", feature_set="full")
    strict = load_design(dataset="bottom", feature_set="strict")
    pd.testing.assert_frame_equal(strict.X, full.X.drop(columns=[AMPLITUDE_PROXY]))


def test_pooled_matrix_is_top_stacked_on_bottom():
    top = load_design(dataset="top")
    bottom = load_design(dataset="bottom")
    pooled = load_design(dataset="pooled")
    stacked = pd.concat([top.X, bottom.X], ignore_index=True)
    pd.testing.assert_frame_equal(pooled.X, stacked)


def test_pooled_labels_differ_from_per_sensor_labels_for_six_events():
    top = load_design(dataset="top")
    bottom = load_design(dataset="bottom")
    pooled = load_design(dataset="pooled")
    per_sensor = np.concatenate([top.y, bottom.y])
    assert int((per_sensor != pooled.y).sum()) == 6


def test_the_shared_date_is_one_pooled_group_holding_both_sensors():
    _, labels = load_tables()
    pooled = load_design(dataset="pooled")
    in_group = pooled.groups == SHARED_DATE
    assert int(in_group.sum()) == 12
    assert set(labels.loc[in_group, "sensor"]) == {"top", "bottom"}


def test_the_shared_date_is_the_largest_pooled_group():
    pooled = load_design(dataset="pooled")
    values, counts = np.unique(pooled.groups, return_counts=True)
    assert values[counts.argmax()] == SHARED_DATE
    assert int(counts.max()) == 12


def test_only_one_date_is_shared_between_the_two_sensors():
    top = load_design(dataset="top")
    bottom = load_design(dataset="bottom")
    assert len(set(top.groups) & set(bottom.groups)) == 1


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        load_design(dataset="middle")


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError):
        load_design(feature_set="everything")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tables(features_path=tmp_path / "not_here.csv")


def test_misaligned_sensor_columns_raise(tmp_path):
    features, labels = load_tables()
    scrambled = labels.copy()
    scrambled["sensor"] = scrambled["sensor"].to_numpy()[::-1]
    features_path = tmp_path / "features.csv"
    labels_path = tmp_path / "labels.csv"
    features.to_csv(features_path, index=False)
    scrambled.to_csv(labels_path, index=False)
    with pytest.raises(ValueError, match="row for row"):
        load_tables(features_path=features_path, labels_path=labels_path)