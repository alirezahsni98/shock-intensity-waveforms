"""Tests for the pooled sensor exposure and the label-threshold exposure in shockshape.exposures.

Written 29 September 2026. The within-sensor shuffle is tested the way the
within-date shuffle was in Stage 6: on a design whose label is the sensor, where
a restricted shuffle can change nothing. The fold-median labels are tested on
ten distinct values, where the answer can be worked out by hand: no held-out
label changes, exactly one training label changes whenever a low event is held
out, and a most-frequent dummy classifier shows the tilt in the training classes
that the fold cut creates (added in review on 29 September 2026).
"""

import numpy as np
import pandas as pd
import pytest

from shockshape.datasets import Design, load_design, load_tables
from shockshape.exposures import (
    dataset_rows,
    design_grouped_by_sensor,
    evaluate_with_fold_median_labels,
    fold_median_labels,
    label_quantity,
    sensor_only_predictions,
    within_sensor_permutation_test,
)
from shockshape.labels import median_split
from shockshape.validation import permutation_test


def labelled_by_sensor():
    y = np.array([0] * 20 + [1] * 20)
    X = pd.DataFrame({"a": y + np.linspace(0, 0.1, 40), "b": np.linspace(0, 1, 40)})
    sensors = np.array(["bottom"] * 20 + ["top"] * 20)
    return Design(X, y, np.array(["2026-01-01"] * 40), "synthetic", "test", "label"), sensors


def test_a_within_sensor_shuffle_cannot_move_labels_between_sensors():
    design, sensors = labelled_by_sensor()
    result = within_sensor_permutation_test(design, sensors, "svm", n_permutations=9, random_state=0)
    assert np.all(result.permutation_scores == result.score)
    assert result.p_value == 1.0
    assert result.shuffle == "within_sensors"


def test_the_within_sensor_score_equals_the_free_score():
    design = load_design("pooled", "full")
    _, sensors = label_quantity("pooled")
    within = within_sensor_permutation_test(design, sensors, "svm", n_permutations=2, random_state=0)
    free = permutation_test(design, "svm", "loocv", n_permutations=2, random_state=0)
    assert within.score == free.score


def test_grouping_by_sensor_leaves_the_original_design_alone():
    design, sensors = labelled_by_sensor()
    grouped = design_grouped_by_sensor(design, sensors)
    assert np.array_equal(grouped.groups, sensors)
    assert set(design.groups) == {"2026-01-01"}


def test_grouping_by_sensor_refuses_the_wrong_number_of_names():
    design, sensors = labelled_by_sensor()
    with pytest.raises(ValueError):
        design_grouped_by_sensor(design, sensors[:-1])


def test_the_sensor_only_rule_on_a_worked_example():
    sensors = np.array(["a"] * 4 + ["b"] * 4)
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    # Each sensor's minority event is outvoted by the others and missed; every other event is right.
    assert np.array_equal(sensor_only_predictions(sensors, y), [1, 1, 1, 1, 0, 0, 0, 0])


def test_the_sensor_only_rule_calls_a_tie_low():
    sensors = np.array(["a", "a", "a"])
    y = np.array([1, 0, 0])
    # Holding out the second event leaves one high and one low: a tie, so low.
    assert sensor_only_predictions(sensors, y)[1] == 0


def test_the_label_quantity_lines_up_with_the_stage_four_labels():
    _, labels = load_tables()
    for dataset in ("top", "bottom", "pooled"):
        values, _ = label_quantity(dataset, labels)
        label_column = "y_pooled" if dataset == "pooled" else "y_sensor"
        y_fixed, _, _ = median_split(values)
        assert np.array_equal(y_fixed, labels.loc[dataset_rows(dataset, labels), label_column].to_numpy())
        assert np.array_equal(y_fixed, load_design(dataset, "full").y)


def test_an_unknown_dataset_raises():
    _, labels = load_tables()
    with pytest.raises(ValueError):
        dataset_rows("middle", labels)


def test_the_fold_cut_uses_only_the_training_values():
    values = np.arange(1.0, 7.0)
    y_train, y_test, cut = fold_median_labels(values, np.arange(1, 6), np.array([0]))
    assert cut == 4.0
    assert np.array_equal(y_train, [0, 0, 0, 1, 1])
    assert np.array_equal(y_test, [0])


def test_fold_labels_on_ten_distinct_values_match_the_hand_count():
    values = np.arange(1.0, 11.0)
    X = pd.DataFrame({"v": values})
    result = evaluate_with_fold_median_labels(X, values, "svm")
    assert result.n_held_out_changed == 0
    assert np.array_equal(result.n_train_changed, [1] * 5 + [0] * 5)
    assert np.array_equal(result.cuts, [6.0] * 5 + [5.0] * 5)


def test_the_fold_cut_tips_the_training_classes_towards_a_held_out_low_event():
    # Ten distinct values: fixed labels leave 4 of the held-out class against 5, so a most-frequent dummy is always
    # wrong; the fold cut makes the training labels 5 low and 4 high, so the dummy gets every low event right.
    values = np.arange(1.0, 11.0)
    result = evaluate_with_fold_median_labels(pd.DataFrame({"v": values}), values, "dummy")
    assert result.n_correct_fixed == 0
    assert result.n_correct == 5
    assert np.array_equal(result.y_pred, [0] * 10)


def test_the_fixed_label_predictions_match_the_stage_five_evaluate():
    from shockshape.models import evaluate
    design = load_design("top", "full")
    values, _ = label_quantity("top")
    result = evaluate_with_fold_median_labels(design.X, values, "svm")
    assert np.array_equal(result.y_pred_fixed, evaluate(design, "svm", "loocv", 0).y_pred)


def test_class_weights_are_refused_for_the_dummy():
    values = np.arange(1.0, 11.0)
    with pytest.raises(ValueError):
        evaluate_with_fold_median_labels(pd.DataFrame({"v": values}), values, "dummy", class_weight="balanced")
