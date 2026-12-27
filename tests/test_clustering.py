"""Tests for the Stage 9 clustering analyses in shockshape.clustering.

Written 10 November 2026. Every test uses synthetic numbers whose answer is known
in advance, except the last one, which only checks that the log peaks load in the
right order and runs no analysis on them, so nothing here can show a Stage 9
result before the pre-registration is committed. The bootstrap and permutation
counts are kept tiny so the suite stays fast; the counts used for results are
set in run_stage9.py.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import shockshape.clustering as clustering
from shockshape.benchmarks import shuffled_labels
from shockshape.clustering import (
    alternative_parameters,
    bootstrap_lr_test,
    cluster_labels,
    cluster_permutation_test,
    comparison_table,
    decision_rule,
    describe_log_peaks,
    dip_test,
    evaluate_with_fold_cluster_labels,
    exponential_null_scale,
    fit_mixture,
    fit_or_constant,
    fit_skewnorm,
    information_criteria,
    log_peaks,
    lr_statistic,
    null_sampler,
    range_end_events,
    recall_columns,
    rejects,
    run_simulation,
    simulation_cells,
    stability,
    total_log_likelihood,
)
from shockshape.datasets import load_tables
from shockshape.models import build_pipeline


def two_far_groups(n=40, seed=0):
    rng = np.random.default_rng(seed)
    half = n // 2
    return np.concatenate([rng.normal(1.0, 0.1, half), rng.normal(3.0, 0.1, n - half)])


def skewed_one_group(n=50, seed=0):
    rng = np.random.default_rng(seed)
    return np.log(2.0) + rng.exponential(0.6, n)


def test_every_mixture_uses_the_registered_settings():
    model = fit_mixture(skewed_one_group(), 2)
    assert model.covariance_type == "tied"
    assert model.n_init == 10
    assert model.random_state == 0
    assert np.ravel(model.covariances_).shape == (1,)


def test_a_three_way_tie_cannot_shrink_a_component_onto_itself():
    values = skewed_one_group()
    values[1:3] = values[0]
    sigma = float(np.sqrt(np.ravel(fit_mixture(values, 2).covariances_)[0]))
    assert sigma > 0.1


def test_cluster_labels_split_the_values_at_one_cut():
    values = skewed_one_group(seed=3)
    labels = cluster_labels(values)
    order = np.argsort(values)
    assert np.all(np.diff(labels.fitted[order]) >= 0)
    assert labels.upper_mean > labels.lower_mean
    if 0 < labels.fitted.sum() < len(values):
        assert values[labels.fitted == 0].max() <= labels.cut <= values[labels.fitted == 1].min()


def test_the_reported_cut_is_where_the_posterior_changes_sides():
    labels = cluster_labels(two_far_groups())
    near = cluster_labels(two_far_groups(), np.array([labels.cut - 1e-6, labels.cut + 1e-6]))
    assert list(near.assigned) == [0, 1]


def test_held_out_values_are_labelled_by_the_training_mixture_alone():
    values = two_far_groups()
    labels = cluster_labels(values, np.array([0.5, 1.0, 3.0, 3.5]))
    assert list(labels.assigned) == [0, 0, 1, 1]
    assert labels.fitted.sum() == 20


def test_the_statistic_is_large_for_two_far_groups_and_small_for_one():
    assert lr_statistic(two_far_groups()).value > 30
    rng = np.random.default_rng(1)
    assert lr_statistic(rng.normal(0, 1, 50)).value < 10


def test_information_criteria_follow_their_formulas():
    values = skewed_one_group()
    table = information_criteria(values)
    assert list(table["n_components"]) == [1, 2, 3, 4]
    expected_bic = -2 * table["log_likelihood"] + table["n_parameters"] * np.log(len(values))
    assert np.allclose(table["bic"], expected_bic)
    assert np.isclose(table["icl"].iloc[0], table["bic"].iloc[0])
    assert np.all(table["icl"] >= table["bic"] - 1e-9)


def test_the_dip_test_is_the_package_default_and_rejects_two_far_groups():
    import diptest

    values = two_far_groups(100)
    dip, p = dip_test(values)
    assert (dip, p) == tuple(float(v) for v in diptest.diptest(values))
    assert p < 0.01
    assert dip_test(np.random.default_rng(2).normal(0, 1, 100))[1] > 0.05


def test_the_skew_normal_fit_recovers_a_known_distribution():
    values = stats.skewnorm.rvs(4.0, loc=1.0, scale=0.8, size=3000, random_state=np.random.default_rng(4))
    fit = fit_skewnorm(values)
    assert fit.ok
    assert 2.5 < fit.a < 7.0
    assert abs(fit.loc - 1.0) < 0.1 and abs(fit.scale - 0.8) < 0.1


def test_the_skew_normal_fit_keeps_the_better_of_the_two_starts():
    values = skewed_one_group(seed=7)
    fit = fit_skewnorm(values)
    a, loc, scale = stats.skewnorm.fit(values)
    scipy_start = np.sum(stats.skewnorm.logpdf(values, a, loc, scale))
    a, loc, scale = stats.skewnorm.fit(values, 0.0, loc=np.mean(values), scale=np.std(values))
    zero_start = np.sum(stats.skewnorm.logpdf(values, a, loc, scale))
    assert np.isclose(fit.log_likelihood, max(scipy_start, zero_start))


def test_a_fit_without_a_finite_likelihood_is_reported_as_failed():
    fit = fit_skewnorm(np.array([1.0, np.inf, 2.0]))
    assert not fit.ok and fit.start == "none" and np.isnan(fit.a)


def test_a_failed_skew_normal_fit_means_no_groups(monkeypatch):
    failed = clustering.SkewNormalFit(False, np.nan, np.nan, np.nan, np.nan, "none")
    monkeypatch.setattr(clustering, "fit_skewnorm", lambda values: failed)
    result, bootstrap = decision_rule(two_far_groups(100), n_bootstrap=5)
    assert result["dip_rejects"]
    assert np.isnan(result["p_lr"]) and not result["lr_rejects"]
    assert not result["groups"] and not result["fit_ok"]
    assert len(bootstrap) == 0


def test_the_bootstrap_p_value_uses_the_registered_formula_and_seed():
    values = skewed_one_group()
    first = bootstrap_lr_test(values, "skewnorm", n_bootstrap=9, seed=(5,))
    again = bootstrap_lr_test(values, "skewnorm", n_bootstrap=9, seed=(5,))
    assert np.array_equal(first.bootstrap, again.bootstrap)
    count = int(np.sum(first.bootstrap >= first.statistic))
    assert first.n_at_least_as_large == count
    assert first.p_value == (count + 1) / 10


def test_the_bootstrap_is_the_same_on_one_core_and_on_two():
    values = skewed_one_group()
    one = bootstrap_lr_test(values, "skewnorm", n_bootstrap=6, seed=(5,), n_jobs=1)
    two = bootstrap_lr_test(values, "skewnorm", n_bootstrap=6, seed=(5,), n_jobs=2)
    assert np.array_equal(one.bootstrap, two.bootstrap)


def test_the_bootstrap_draws_its_samples_from_the_fitted_null():
    values = skewed_one_group()
    sampler, description = null_sampler(values, "skewnorm")
    draws = sampler(np.random.default_rng([5, 0]), len(values))
    expected = stats.skewnorm.rvs(description["a"], description["loc"], description["scale"], size=len(values),
                                  random_state=np.random.default_rng([5, 0]))
    assert np.array_equal(draws, expected)


def test_the_exponential_null_starts_at_the_trigger():
    values = skewed_one_group()
    assert np.isclose(exponential_null_scale(values), np.mean(values - np.log(2.0)))
    sampler, description = null_sampler(values, "exponential")
    assert np.all(sampler(np.random.default_rng(0), 500) >= np.log(2.0))
    assert description["share_below_trigger"] == 0.0
    with pytest.raises(ValueError):
        exponential_null_scale(np.array([0.5, 1.0]))


def test_the_two_group_alternatives_keep_the_logger_spread():
    for d in (2, 3, 4):
        low, high, sigma = alternative_parameters(1.5, 0.6, d)
        assert np.isclose(sigma ** 2 * (1 + d ** 2 / 4), 0.6 ** 2)
        assert np.isclose(high - low, d * sigma)
        assert np.isclose((low + high) / 2, 1.5)


def test_the_simulation_cells_keep_each_logger_size_and_a_fixed_order():
    cells = simulation_cells({"bottom": skewed_one_group(50), "top": skewed_one_group(25, seed=1)})
    assert [(c["logger"], c["case"], c["n"]) for c in cells] == [
        ("bottom", "single", 50), ("bottom", "d=2", 50), ("bottom", "d=3", 50), ("bottom", "d=4", 50),
        ("top", "single", 25), ("top", "d=2", 25), ("top", "d=3", 25), ("top", "d=4", 25)]
    assert [c["cell"] for c in cells] == list(range(8))


def test_the_simulation_is_the_same_on_one_core_and_on_two():
    cells = simulation_cells({"bottom": skewed_one_group(30), "top": skewed_one_group(20, seed=1)})[:2]
    rep1, summary1 = run_simulation(cells, n_replicates=2, n_bootstrap=3, random_state=4, n_jobs=1)
    rep2, summary2 = run_simulation(cells, n_replicates=2, n_bootstrap=3, random_state=4, n_jobs=2)
    pd.testing.assert_frame_equal(rep1, rep2)
    assert list(summary1["n_replicates"]) == [2, 2]
    assert (summary1["n_groups"] == rep1.groupby("cell")["groups"].sum().to_numpy()).all()


def test_a_fold_with_one_class_predicts_that_class():
    template = build_pipeline("svm", 0)
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0]})
    model, single = fit_or_constant(template, X, [1, 1, 1])
    assert single and list(model.predict(X)) == [1, 1, 1]
    model, single = fit_or_constant(template, X, [0, 1, 1])
    assert not single


def test_in_fold_cluster_labels_on_two_far_groups():
    values = two_far_groups()
    X = pd.DataFrame({"peak": values})
    result = evaluate_with_fold_cluster_labels(X, values, "svm", 0)
    assert np.array_equal(result.y_fold, cluster_labels(values).fitted)
    assert result.n_correct == len(values)
    assert result.n_single_class_folds == 0
    assert result.floor == 0.5


def test_the_retraining_permutation_reuses_the_stage6_shuffles():
    values = two_far_groups(20)
    rng = np.random.default_rng(8)
    X = pd.DataFrame({"peak": values + rng.normal(0, 0.05, 20), "noise": rng.normal(size=20)})
    result = cluster_permutation_test(X, values, "svm", n_permutations=4, random_state=0, n_jobs=1)
    first = next(shuffled_labels(values, 4, 0))
    by_hand = evaluate_with_fold_cluster_labels(X, first, "svm", 0)
    assert result.permutation_scores[0] == by_hand.n_correct / 20
    assert result.p_value == (np.sum(result.permutation_scores >= result.score) + 1) / 5
    two = cluster_permutation_test(X, values, "svm", n_permutations=4, random_state=0, n_jobs=2)
    assert np.array_equal(result.permutation_scores, two.permutation_scores)


def test_recall_is_missing_for_a_class_without_events():
    out = recall_columns([1, 1, 1], [1, 0, 1])
    assert out["recall_high"] == 2 / 3
    assert np.isnan(out["recall_low"])


def test_a_nan_p_value_never_rejects():
    assert rejects(0.05) and not rejects(0.051) and not rejects(np.nan)


def test_two_far_groups_are_perfectly_stable():
    table = stability(two_far_groups(), n_resamples=10, seed=(3, 0))
    assert list(table["group"]) == ["low", "high"]
    assert np.allclose(table["mean_jaccard"], 1.0)
    assert table["stable"].all()


def test_range_end_events_counts_whole_steps():
    step = 0.192
    x = np.zeros((3, 4))
    y = np.zeros((3, 4))
    z = np.zeros((3, 4))
    x[0, 2] = 128 * step
    z[1, 0] = -127 * step
    y[2, 1] = 127 * step
    assert list(range_end_events({"x": x, "y": y, "z": z})) == [True, True, False]


def test_the_description_counts_tied_events():
    values = np.log(np.array([3.31, 3.31, 3.31, 3.85, 3.85, 5.0]))
    out = describe_log_peaks(values)
    assert out["distinct_values"] == 3
    assert out["tied_events"] == 5
    assert out["largest_tie"] == 3
    assert np.isclose(out["min_g"], 3.31)


def test_the_comparison_table_counts_every_event_once():
    values = two_far_groups()
    y_median = (values > np.median(values)).astype(int)
    table, agree = comparison_table(values, y_median)
    assert table["n_events"].sum() == len(values)
    assert agree == len(values)


def test_the_log_peaks_load_in_label_order():
    _, labels = load_tables()
    for logger, n in (("bottom", 50), ("top", 25)):
        values = log_peaks(logger, labels)
        assert len(values) == n
        assert np.allclose(np.exp(values), labels.loc[labels["sensor"] == logger, "vecsum_g"])
        assert np.all(values > np.log(2.0))
    with pytest.raises(ValueError):
        log_peaks("pooled", labels)
