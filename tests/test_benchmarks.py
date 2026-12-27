"""Tests for the single-feature benchmarks, out-of-fold scores and error types in shockshape.benchmarks.

Written 29 September 2026 and revised in review the same day, when the
crest_factor logistic regression was removed from the module. The rule is
tested on synthetic designs where the right feature and the right answer are
known: one column that separates the classes perfectly among columns of noise.
The shuffles are tested against scikit-learn's own permutation_test_score, so
that the claim in the module docstring, that the rule sees the same shuffles as
the Stage 6 models, is checked rather than assumed.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import LeaveOneOut, permutation_test_score

from shockshape.benchmarks import (
    add_recalls,
    best_single_feature_rule,
    check_stage5_seeds,
    error_type_table,
    error_types,
    out_of_fold,
    rule_permutation_test,
    shuffled_labels,
    spearman_columns,
    threshold_free_summary,
)
from shockshape.datasets import load_design
from shockshape.models import build_pipeline, evaluate


def separable_design(n=30, seed=0, sign=1.0):
    """Three noise columns and one column that separates the classes perfectly, in the given direction."""
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(0, 1, (n, 4))
    X[:, 2] = sign * (y * 10.0 + rng.uniform(0, 1, n))
    return X, y


def test_spearman_columns_matches_scipy():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (25, 3))
    y = rng.integers(0, 2, 25)
    expected = [spearmanr(X[:, j], y).statistic for j in range(3)]
    np.testing.assert_allclose(spearman_columns(X, y), expected, atol=1e-12)


def test_a_constant_column_gets_nan():
    X = np.column_stack([np.ones(10), np.arange(10.0)])
    rho = spearman_columns(X, np.arange(10) % 2)
    assert np.isnan(rho[0]) and np.isfinite(rho[1])


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_rule_finds_the_separating_column_in_every_fold(sign):
    X, y = separable_design(sign=sign)
    result = best_single_feature_rule(X, y)
    assert np.all(result.chosen == 2)
    assert np.array_equal(result.y_pred, y)
    assert np.all((result.scores > 0) == (y == 1))


def test_an_event_at_the_training_median_is_called_low():
    # Held-out value 3 equals the median of the other four values [1, 2, 4, 5] only after the choice; build it directly.
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 1, 1, 1])
    result = best_single_feature_rule(X, y)
    # Without event 2 the training values are 1, 2, 4, 5, whose median is 3, so event 2 sits exactly on it.
    assert result.y_pred[2] == 0


def test_the_rule_refuses_training_labels_of_one_class():
    with pytest.raises(ValueError):
        best_single_feature_rule(np.arange(6.0).reshape(-1, 1), np.array([0, 0, 0, 0, 0, 1]))


class OrderSensitive(ClassifierMixin, BaseEstimator):
    """Predicts one label that depends on the exact order of the training labels, so its accuracy exposes the shuffle."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.label_ = int(np.sum(y * np.arange(1, len(y) + 1)) % 2)
        return self

    def predict(self, X):
        return np.full(len(X), self.label_)


def test_the_shuffles_are_the_ones_permutation_test_score_uses():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 20)
    X = np.zeros((20, 1))
    _, sklearn_scores, _ = permutation_test_score(OrderSensitive(), X, y, cv=LeaveOneOut(), n_permutations=25,
                                                  scoring="accuracy", random_state=0)
    ours = []
    for shuffled in shuffled_labels(y, 25, random_state=0):
        predictions = [OrderSensitive().fit(X[np.arange(20) != i], shuffled[np.arange(20) != i]).predict(X[[i]])[0]
                       for i in range(20)]
        ours.append(np.mean(np.array(predictions) == shuffled))
    np.testing.assert_allclose(ours, sklearn_scores, atol=1e-12)


def test_grouped_shuffles_never_move_a_label_between_groups():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    groups = np.array(["a", "a", "a", "b", "b", "b", "b", "b"])
    for shuffled in shuffled_labels(y, 10, random_state=0, groups=groups):
        assert np.array_equal(shuffled, y)


def test_the_rule_permutation_p_value_follows_the_formula():
    X, y = separable_design()
    result = rule_permutation_test(X, y, n_permutations=19, random_state=0)
    at_least_as_good = int(np.sum(result.permutation_scores >= result.score))
    assert result.score == 1.0
    assert result.p_value == pytest.approx((at_least_as_good + 1) / 20)
    assert len(result.permutation_scores) == 19


def test_the_rule_on_pure_noise_is_not_significant():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, (30, 4))
    y = np.array([0, 1] * 15)
    assert rule_permutation_test(X, y, n_permutations=49, random_state=0).p_value > 0.05


def test_the_rule_permutation_refuses_zero_shuffles():
    X, y = separable_design()
    with pytest.raises(ValueError):
        rule_permutation_test(X, y, n_permutations=0)


def test_out_of_fold_svm_predictions_match_the_stage_five_evaluate():
    design = load_design("top", "full")
    result = out_of_fold(design.X, design.y, "svm")
    assert np.array_equal(result.y_pred, evaluate(design, "svm", "loocv", 0).y_pred)


def test_out_of_fold_score_matches_a_fold_fitted_by_hand():
    design = load_design("top", "full")
    result = out_of_fold(design.X, design.y, "svm")
    train = np.arange(design.n_samples) != 3
    fitted = build_pipeline("svm", 0).fit(design.X[train], design.y[train])
    assert result.scores[3] == pytest.approx(fitted.decision_function(design.X.iloc[[3]])[0], abs=1e-12)


def test_out_of_fold_refuses_a_model_it_does_not_score():
    X, y = separable_design()
    with pytest.raises(ValueError):
        out_of_fold(X, y, "logistic")


def test_the_rule_permutation_test_repeats_the_choice_of_feature_on_every_shuffle():
    # With 12 noise columns, choosing the best one on each shuffle gives shuffled scores well above those of one
    # fixed column; a test that kept the column fixed would therefore report a smaller p-value.
    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (30, 12))
    y = np.array([0, 1] * 15)
    result = rule_permutation_test(X, y, n_permutations=49, random_state=0)
    fixed = [np.mean(best_single_feature_rule(X[:, [0]], s).y_pred == s) for s in shuffled_labels(y, 49, 0)]
    assert np.mean(result.permutation_scores) >= np.mean(fixed)


def test_the_seed_check_refuses_a_single_seed_file():
    with pytest.raises(ValueError):
        check_stage5_seeds(pd.DataFrame({"seed": [0, 0, 0]}))
    check_stage5_seeds(pd.DataFrame({"seed": [0, 1, 2, 3, 4, 0]}))


def test_a_perfect_ranking_gives_auc_one_and_rho_one():
    scores = np.arange(10.0)
    assert threshold_free_summary(scores, (scores > 4.5).astype(int), scores + 100) == pytest.approx((1.0, 1.0))
    auc, rho = threshold_free_summary(-scores, (scores > 4.5).astype(int), scores)
    assert (auc, rho) == pytest.approx((0.0, -1.0))


def test_error_types_are_named_for_the_mistake():
    counts = error_types(np.array([1, 1, 1, 0, 0]), np.array([0, 1, 1, 1, 0]))
    assert counts == {"true_low": 1, "false_high": 1, "false_low": 1, "true_high": 2}


def test_recalls_and_their_intervals():
    table = add_recalls(pd.DataFrame({"true_low": [21], "false_high": [4], "false_low": [4], "true_high": [21]}))
    assert table["recall_high"].iloc[0] == pytest.approx(21 / 25)
    assert table["recall_high_ci_low"].iloc[0] < 21 / 25 < table["recall_high_ci_high"].iloc[0]


def test_the_error_table_reads_only_the_requested_scheme_and_seed():
    runs = pd.DataFrame({
        "dataset": ["bottom"] * 3, "feature_set": ["full"] * 3, "model": ["svm", "svm", "rf"],
        "scheme": ["loocv", "group", "loocv"], "seed": [0, 0, 1], "n_samples": [50] * 3,
        "true_low": [21, 20, 22], "false_high": [4, 5, 3], "false_low": [4, 3, 2], "true_high": [21, 22, 23],
    })
    table = error_type_table(runs)
    assert len(table) == 1 and table["false_low"].iloc[0] == 4
