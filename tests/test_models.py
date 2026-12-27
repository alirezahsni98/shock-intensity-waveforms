"""Tests for the Stage 5 pipelines and cross-validation runner.

Written 22 September 2026. The test that matters most here is the one checking
that the scaler inside the pipeline is fitted on the training rows alone, since
that is the property the whole leakage argument rests on.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from shockshape.datasets import Design, load_design
from shockshape.models import (
    DEFAULT_N_SPLITS,
    MODELS,
    N_TREES,
    SCHEMES,
    build_pipeline,
    evaluate,
    make_splitter,
)


@pytest.fixture(scope="module")
def bottom():
    return load_design(dataset="bottom", feature_set="full")


@pytest.fixture(scope="module")
def top():
    return load_design(dataset="top", feature_set="full")


def test_pipeline_starts_with_the_scaler():
    pipeline = build_pipeline("svm")
    assert list(pipeline.named_steps) == ["scaler", "clf"]
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)


@pytest.mark.parametrize(
    "model,expected",
    [("svm", SVC), ("rf", RandomForestClassifier), ("dummy", DummyClassifier)],
)
def test_pipeline_carries_the_requested_estimator(model, expected):
    assert isinstance(build_pipeline(model).named_steps["clf"], expected)


def test_forest_has_two_hundred_trees():
    assert N_TREES == 200
    assert build_pipeline("rf").named_steps["clf"].n_estimators == N_TREES


def test_svm_uses_an_rbf_kernel_at_untuned_defaults():
    clf = build_pipeline("svm").named_steps["clf"]
    assert clf.kernel == "rbf"
    assert clf.C == 1.0
    assert clf.gamma == "scale"


def test_scaler_is_fitted_on_training_rows_only(bottom):
    pipeline = build_pipeline("svm")
    train = np.arange(30)
    pipeline.fit(bottom.X.iloc[train], bottom.y[train])
    fitted_mean = pipeline.named_steps["scaler"].mean_
    np.testing.assert_allclose(
        fitted_mean, bottom.X.iloc[train].to_numpy().mean(axis=0)
    )
    assert not np.allclose(fitted_mean, bottom.X.to_numpy().mean(axis=0))


@pytest.mark.parametrize(
    "scheme,expected",
    [
        ("loocv", LeaveOneOut),
        ("stratified", StratifiedKFold),
        ("group", LeaveOneGroupOut),
    ],
)
def test_make_splitter_returns_the_requested_splitter(scheme, expected):
    assert isinstance(make_splitter(scheme), expected)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_pipeline("neural_network")


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        make_splitter("bootstrap")


@pytest.mark.parametrize("scheme", SCHEMES)
def test_every_event_is_held_out_exactly_once(bottom, scheme):
    result = evaluate(bottom, model="svm", scheme=scheme)
    assert int(result.fold_sizes.sum()) == bottom.n_samples
    assert len(result.y_pred) == bottom.n_samples
    assert set(np.unique(result.y_pred)) <= {0, 1}


def test_fold_counts_follow_the_scheme(bottom):
    assert evaluate(bottom, scheme="loocv").n_folds == bottom.n_samples
    assert evaluate(bottom, scheme="group").n_folds == bottom.n_groups
    assert evaluate(bottom, scheme="stratified").n_folds == DEFAULT_N_SPLITS


def test_accuracy_is_computed_over_the_pooled_predictions(bottom):
    result = evaluate(bottom, model="svm", scheme="group")
    assert result.accuracy == pytest.approx((result.y_true == result.y_pred).mean())


def test_confusion_matrix_totals_match_the_sample_count(bottom):
    result = evaluate(bottom, model="svm", scheme="loocv")
    assert result.confusion.sum() == bottom.n_samples
    assert np.trace(result.confusion) == pytest.approx(
        result.accuracy * bottom.n_samples
    )


@pytest.mark.parametrize("model", MODELS)
def test_repeating_a_run_gives_the_same_accuracy(top, model):
    first = evaluate(top, model=model, scheme="stratified", random_state=0)
    second = evaluate(top, model=model, scheme="stratified", random_state=0)
    assert first.accuracy == second.accuracy


def test_the_svm_under_loocv_does_not_depend_on_the_seed(bottom):
    first = evaluate(bottom, model="svm", scheme="loocv", random_state=0)
    second = evaluate(bottom, model="svm", scheme="loocv", random_state=7)
    assert first.accuracy == second.accuracy


def test_the_dummy_scores_zero_under_loocv_on_a_balanced_dataset(bottom):
    assert bottom.class_counts[0] == bottom.class_counts[1]
    assert evaluate(bottom, model="dummy", scheme="loocv").accuracy == 0.0


def test_stratified_folds_refuse_a_class_too_small_to_split():
    tiny = Design(
        X=pd.DataFrame({"a": [0.0, 1.0, 2.0]}),
        y=np.array([0, 0, 1]),
        groups=np.array(["a", "a", "b"]),
        dataset="tiny",
        feature_set="full",
        label_column="y",
    )
    with pytest.raises(ValueError, match="smaller class"):
        evaluate(tiny, scheme="stratified")


def test_no_ignored_groups_warning_is_emitted(bottom):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        evaluate(bottom, model="svm", scheme="loocv")
        evaluate(bottom, model="svm", scheme="stratified")
    assert not any("groups parameter is ignored" in str(w.message) for w in caught)