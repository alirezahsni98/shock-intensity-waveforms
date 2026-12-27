"""Tests for the interval, the permutation tests and the importance in shockshape.validation."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta, binom
from statsmodels.stats.proportion import proportion_confint

from shockshape.datasets import Design, load_design
from shockshape.models import build_pipeline, evaluate, make_splitter
from shockshape.validation import clopper_pearson, fold_permutation_importance, permutation_test

# Correct-out-of-n pairs taken from the Stage 5 results table: Bottom SVM,
# Bottom forest, Top SVM, and pooled SVM, all full features under leave-one-out.
CASES = [(42, 50), (46, 50), (17, 25), (70, 75)]


def test_matches_the_hand_check_for_the_bottom_svm():
    low, high = clopper_pearson(42, 50)
    assert low == pytest.approx(0.7088736934048894, abs=1e-12)
    assert high == pytest.approx(0.9282992328167138, abs=1e-12)


@pytest.mark.parametrize("correct, n", CASES)
def test_matches_the_beta_quantile_formula(correct, n):
    low, high = clopper_pearson(correct, n)
    assert low == pytest.approx(beta.ppf(0.025, correct, n - correct + 1), abs=1e-12)
    assert high == pytest.approx(beta.ppf(0.975, correct + 1, n - correct), abs=1e-12)


@pytest.mark.parametrize("correct, n", CASES)
def test_each_tail_holds_alpha_over_two(correct, n):
    low, high = clopper_pearson(correct, n)
    assert binom.sf(correct - 1, n, low) == pytest.approx(0.025, abs=1e-9)
    assert binom.cdf(correct, n, high) == pytest.approx(0.025, abs=1e-9)


def test_is_not_the_wald_interval():
    wald_low, wald_high = proportion_confint(42, 50, alpha=0.05, method="normal")
    low, high = clopper_pearson(42, 50)
    assert low != pytest.approx(wald_low, abs=1e-6)
    assert high != pytest.approx(wald_high, abs=1e-6)


def test_no_correct_predictions_gives_a_lower_bound_of_zero():
    low, high = clopper_pearson(0, 50)
    assert low == 0.0
    assert 0.0 < high < 1.0


def test_all_correct_predictions_gives_an_upper_bound_of_one():
    low, high = clopper_pearson(50, 50)
    assert high == 1.0
    assert 0.0 < low < 1.0


def test_bounds_are_plain_floats():
    low, high = clopper_pearson(42, 50)
    assert type(low) is float
    assert type(high) is float


def test_a_non_integer_count_raises():
    with pytest.raises(TypeError):
        clopper_pearson(42.0, 50)


def test_a_count_above_n_raises():
    with pytest.raises(ValueError):
        clopper_pearson(51, 50)


def test_a_non_positive_n_raises():
    with pytest.raises(ValueError):
        clopper_pearson(0, 0)


# The permutation tests below use a handful of shuffles so the suite stays fast.
# They check that the wrapper runs the Stage 5 model and reports what the
# scikit-learn docstring says it reports, not what the p-value turns out to be.


@pytest.fixture(scope="module")
def bottom_svm():
    design = load_design("bottom", "full")
    return design, permutation_test(design, "svm", "loocv", n_permutations=19, random_state=0)


def test_permutation_score_reproduces_the_stage_five_bottom_svm(bottom_svm):
    design, result = bottom_svm
    assert result.score == pytest.approx(evaluate(design, "svm", "loocv", 0).accuracy, abs=1e-12)
    assert result.score == pytest.approx(0.84, abs=1e-12)


def test_p_value_follows_the_documented_formula(bottom_svm):
    _, result = bottom_svm
    at_least_as_good = int(np.sum(result.permutation_scores >= result.score))
    assert result.p_value == pytest.approx((at_least_as_good + 1) / (19 + 1), abs=1e-12)


def test_there_is_one_permutation_score_per_shuffle(bottom_svm):
    _, result = bottom_svm
    assert len(result.permutation_scores) == 19


def test_the_result_records_its_configuration(bottom_svm):
    _, result = bottom_svm
    assert (result.dataset, result.feature_set, result.model, result.scheme) == (
        "bottom", "full", "svm", "loocv")
    assert (result.random_state, result.n_permutations) == (0, 19)


def test_a_repeated_run_gives_identical_shuffled_scores():
    design = load_design("top", "full")
    first = permutation_test(design, "svm", "loocv", n_permutations=9, random_state=0)
    second = permutation_test(design, "svm", "loocv", n_permutations=9, random_state=0)
    assert np.array_equal(first.permutation_scores, second.permutation_scores)
    assert first.p_value == second.p_value


def test_parallel_and_single_core_runs_give_identical_shuffled_scores():
    design = load_design("top", "full")
    serial = permutation_test(design, "svm", "loocv", n_permutations=8, random_state=0, n_jobs=1)
    parallel = permutation_test(design, "svm", "loocv", n_permutations=8, random_state=0, n_jobs=-1)
    assert np.array_equal(serial.permutation_scores, parallel.permutation_scores)
    assert serial.p_value == parallel.p_value


def test_stratified_score_equals_the_pooled_stage_five_accuracy():
    design = load_design("top", "full")
    result = permutation_test(design, "svm", "stratified", n_permutations=1, random_state=0)
    assert result.score == pytest.approx(evaluate(design, "svm", "stratified", 0).accuracy, abs=1e-12)


@pytest.mark.parametrize("dataset", ["top", "bottom", "pooled"])
def test_stratified_folds_all_hold_the_same_number_of_events(dataset):
    design = load_design(dataset, "full")
    splitter = make_splitter("stratified", n_splits=5, random_state=0)
    sizes = {len(test) for _, test in splitter.split(design.X, design.y)}
    assert len(sizes) == 1


def test_the_group_scheme_is_refused():
    with pytest.raises(ValueError):
        permutation_test(load_design("bottom", "full"), "svm", "group", n_permutations=1)


def test_zero_permutations_raises():
    with pytest.raises(ValueError):
        permutation_test(load_design("bottom", "full"), "svm", "loocv", n_permutations=0)


# The within-date tests check that the restricted shuffle really is restricted,
# that it leaves the unshuffled score alone, and that it raises no warning.


def test_within_date_score_equals_the_free_score():
    design = load_design("bottom", "full")
    free = permutation_test(design, "svm", "loocv", n_permutations=3, random_state=0)
    within = permutation_test(design, "svm", "loocv", n_permutations=3, random_state=0,
                              shuffle="within_dates")
    assert within.score == free.score
    assert within.shuffle == "within_dates" and free.shuffle == "free"


def test_within_date_shuffle_cannot_move_labels_between_dates():
    y = np.array([0] * 25 + [1] * 25)
    X = pd.DataFrame({"a": y + np.linspace(0, 0.1, 50), "b": np.linspace(0, 1, 50)})
    groups = np.array(["low_date"] * 25 + ["high_date"] * 25)
    design = Design(X, pd.Series(y), groups, "synthetic", "test", "label")
    result = permutation_test(design, "svm", "loocv", n_permutations=9, random_state=0,
                              shuffle="within_dates")
    assert np.all(result.permutation_scores == result.score)
    assert result.p_value == 1.0


def test_within_date_shuffle_raises_no_ignored_groups_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        permutation_test(load_design("top", "full"), "svm", "loocv", n_permutations=2,
                         random_state=0, shuffle="within_dates")
    assert not any("groups parameter is ignored" in str(w.message) for w in caught)


def test_within_date_parallel_and_single_core_runs_agree():
    design = load_design("top", "full")
    serial = permutation_test(design, "svm", "loocv", n_permutations=8, random_state=0,
                              n_jobs=1, shuffle="within_dates")
    parallel = permutation_test(design, "svm", "loocv", n_permutations=8, random_state=0,
                                n_jobs=-1, shuffle="within_dates")
    assert np.array_equal(serial.permutation_scores, parallel.permutation_scores)


def test_an_unknown_shuffle_raises():
    with pytest.raises(ValueError):
        permutation_test(load_design("top", "full"), "svm", "loocv", n_permutations=1,
                         shuffle="by_sensor")


# The importance tests use one split seed and a few shuffles so they stay fast.


@pytest.fixture(scope="module")
def bottom_importance():
    design = load_design("bottom", "full")
    return design, fold_permutation_importance(design, "svm", n_split_repeats=1, n_repeats=3)


def test_importance_has_one_row_per_fold_and_feature(bottom_importance):
    design, table = bottom_importance
    assert len(table) == 5 * design.X.shape[1]
    assert set(table["feature"]) == set(design.X.columns)


def test_importance_baseline_matches_a_fold_fitted_by_hand(bottom_importance):
    design, table = bottom_importance
    y = np.asarray(design.y)
    train, test = next(make_splitter("stratified", n_splits=5, random_state=0).split(design.X, y))
    pipeline = build_pipeline("svm", 0).fit(design.X.iloc[train], y[train])
    expected = np.mean(pipeline.predict(design.X.iloc[test]) == y[test])
    first_fold = table[(table["split_seed"] == 0) & (table["fold"] == 0)]
    assert np.allclose(first_fold["baseline_accuracy"], expected)


def test_different_split_seeds_give_different_folds():
    design = load_design("bottom", "full")
    y = np.asarray(design.y)
    first = [tuple(test) for _, test in make_splitter("stratified", n_splits=5, random_state=0).split(design.X, y)]
    second = [tuple(test) for _, test in make_splitter("stratified", n_splits=5, random_state=1).split(design.X, y)]
    assert first != second


def test_importance_is_repeatable():
    design = load_design("top", "full")
    first = fold_permutation_importance(design, "svm", n_split_repeats=1, n_repeats=3)
    second = fold_permutation_importance(design, "svm", n_split_repeats=1, n_repeats=3)
    assert first.equals(second)


def test_a_constant_feature_has_zero_importance_and_a_decisive_one_does_not():
    rng = np.random.default_rng(0)
    y = np.array([0] * 25 + [1] * 25)
    X = pd.DataFrame({"decisive": y + rng.normal(0, 0.1, 50), "constant": np.ones(50)})
    design = Design(X, pd.Series(y), None, "synthetic", "test", "label")
    table = fold_permutation_importance(design, "svm", n_split_repeats=1, n_repeats=5)
    by_feature = table.groupby("feature")["importance"].mean()
    assert by_feature["constant"] == 0.0
    assert by_feature["decisive"] > 0.3


def test_importance_refuses_zero_repeats():
    with pytest.raises(ValueError):
        fold_permutation_importance(load_design("top", "full"), "svm", n_repeats=0)
