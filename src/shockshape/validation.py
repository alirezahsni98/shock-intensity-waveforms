"""Statistical validation of the Stage 5 accuracies.

Written 23 September 2026. This module attaches uncertainty to the accuracies
that Stage 5 produced. It holds three things: the Clopper-Pearson exact
confidence interval for a proportion of correct predictions, a permutation test
that asks how often a model trained on shuffled labels scores as well as the
real one, and permutation importance measured on held-out events.

The interval comes from statsmodels' proportion_confint with method="beta"
passed explicitly. In statsmodels 0.15.0 the default is method="normal", the
Wald approximation, which behaves worst close to 0 and 1, where these
accuracies sit, and a call that left the argument out would return it without
any warning. The installed docstring confirms that "beta" is the
Clopper-Pearson interval, and one result, 42 correct out of 50, was checked by
hand against the beta quantiles and against the binomial tail probabilities
that define the interval. The tests in tests/test_validation.py repeat that
check. The interval treats the held-out predictions as independent trials, each
correct with the same probability. Cross-validated predictions do not fully
meet that assumption, because the training folds overlap, so these intervals
are read as a statement about the size of the uncertainty rather than as an
exact coverage guarantee.

The permutation test wraps scikit-learn's permutation_test_score around the
same pipeline and splitter that produced the Stage 5 table, through
build_pipeline and make_splitter, so the p-value belongs to that model and not
to a rebuilt copy of it. Accuracy is passed as the scoring rule explicitly
rather than left to the pipeline's default. The installed docstring gives the
p-value as (C + 1) / (n_permutations + 1), where C is the number of shuffled
datasets scoring at least as well as the real one, so the smallest p-value
that can be reported is 1 / (n_permutations + 1). The default of 999 shuffles
puts that floor at 0.001.

The shuffles can be spread across processor cores through n_jobs, which
scikit-learn passes on to permutation_test_score. The test suite checks that a
run on all cores produces exactly the same shuffled scores as a run on one, so
the choice of n_jobs changes how long a run takes and nothing else.

By default the labels are shuffled freely across all events, which treats every
event as exchangeable with every other under the null hypothesis. Events on the
same date may share an operational cause, so permutation_test can instead
shuffle labels only among events on the same date, through the groups argument
of permutation_test_score. In scikit-learn 1.8.0 that argument is also handed
to the splitter, and LeaveOneOut and StratifiedKFold warn that they ignore it,
so for the within-date shuffle the folds are generated first and passed as a
fixed list. The folds are identical either way; only the warning is avoided.
Events on a date whose events all share one label keep their labels in every
shuffle. The group-aware splitter is still refused, because combining it with a
within-date shuffle is a separate choice that has not been made. Under
leave-one-out and stratified five-fold every fold on these datasets holds the
same number of events, so the mean of the fold accuracies that
permutation_test_score reports equals the accuracy over pooled predictions used
in Stage 5.

Feature importance is measured by permutation on held-out events, not on the
events a model was trained on, because a forest reproduces its own training
data almost perfectly and importance measured there reflects what it memorised
rather than what generalises. Leave-one-out cannot be used for this, since
shuffling a feature across a single held-out event changes nothing, so the
importance runs on stratified five-fold splits, repeated with split seeds 0 to
9. Each fold's pipeline is fitted on its training rows, and scikit-learn's
permutation_importance then shuffles one feature at a time in the held-out rows
and records the drop in accuracy. The importance therefore describes how a model
uses the features on this data, not the leave-one-out figure in the results
table. In scikit-learn 1.8.0 permutation_importance defaults to
random_state=None, so the shuffles are driven here by one generator seeded
once, which makes a run repeatable. When features are strongly correlated,
shuffling one of them costs the model little because it can recover the same
information from a correlated partner, so a low importance does not show that
a feature carries no information.
"""

import operator
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import permutation_test_score
from statsmodels.stats.proportion import proportion_confint

from shockshape.models import build_pipeline, make_splitter


class PermutationResult(NamedTuple):
    dataset: str
    feature_set: str
    model: str
    scheme: str
    random_state: int
    n_permutations: int
    score: float
    permutation_scores: np.ndarray
    p_value: float
    shuffle: str = "free"


def clopper_pearson(correct, n, alpha=0.05):
    """Return the Clopper-Pearson interval for correct out of n as (low, high).

    The count and the total must be whole numbers, which is why the function
    takes them rather than an accuracy. An accuracy such as 0.84 would have to
    be multiplied back by n, and a float can land a hair away from the whole
    number it stands for. The interval is two-sided at level 1 - alpha, with
    alpha / 2 in each tail. Both bounds are returned as plain Python floats.
    """
    correct = operator.index(correct)
    n = operator.index(n)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= correct <= n:
        raise ValueError(f"correct must be between 0 and n={n}, got {correct}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

    low, high = proportion_confint(correct, n, alpha=alpha, method="beta")
    return float(low), float(high)


def permutation_test(design, model="svm", scheme="loocv", n_permutations=999,
                     random_state=0, n_splits=5, n_jobs=None, shuffle="free"):
    """Run a label-permutation test on one Stage 5 configuration.

    The same random_state seeds the model, the splitter and the shuffles, so a
    run can be repeated exactly. n_jobs=None runs on one core and n_jobs=-1 on
    all of them. shuffle="free" permutes labels across all events and
    shuffle="within_dates" only among events on the same date. The group scheme
    is refused for the reason given in the module docstring.
    """
    if scheme == "group":
        raise ValueError(
            "the group scheme is not supported yet: passing groups to "
            "permutation_test_score also restricts the shuffle within dates"
        )
    if shuffle not in ("free", "within_dates"):
        raise ValueError(f"shuffle must be 'free' or 'within_dates', got {shuffle!r}")
    n_permutations = operator.index(n_permutations)
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be at least 1, got {n_permutations}")

    pipeline = build_pipeline(model, random_state)
    splitter = make_splitter(scheme, n_splits=n_splits, random_state=random_state)
    if shuffle == "within_dates":
        cv = list(splitter.split(design.X, design.y))
        groups = design.groups
    else:
        cv = splitter
        groups = None
    score, permutation_scores, p_value = permutation_test_score(
        pipeline,
        design.X,
        design.y,
        groups=groups,
        cv=cv,
        n_permutations=n_permutations,
        scoring="accuracy",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return PermutationResult(
        dataset=design.dataset,
        feature_set=design.feature_set,
        model=model,
        scheme=scheme,
        random_state=random_state,
        n_permutations=n_permutations,
        score=float(score),
        permutation_scores=permutation_scores,
        p_value=float(p_value),
        shuffle=shuffle,
    )


def fold_permutation_importance(design, model="svm", n_split_repeats=10, n_splits=5,
                                n_repeats=20, random_state=0):
    """Return held-out permutation importance for every fold as a DataFrame.

    Each row is one feature in one held-out fold: the split seed, the fold
    number, the feature, the fold's accuracy before any shuffling, and the
    mean drop in accuracy over n_repeats shuffles of that feature. The model
    is built with random_state, the splits use seeds 0 to n_split_repeats - 1,
    and the shuffles come from a generator seeded with random_state.
    """
    n_split_repeats = operator.index(n_split_repeats)
    n_repeats = operator.index(n_repeats)
    if n_split_repeats < 1 or n_repeats < 1:
        raise ValueError("n_split_repeats and n_repeats must both be at least 1")

    X = design.X
    y = np.asarray(design.y)
    features = list(X.columns)
    rng = np.random.RandomState(random_state)

    rows = []
    for split_seed in range(n_split_repeats):
        splitter = make_splitter("stratified", n_splits=n_splits, random_state=split_seed)
        for fold, (train, test) in enumerate(splitter.split(X, y)):
            pipeline = build_pipeline(model, random_state)
            pipeline.fit(X.iloc[train], y[train])
            baseline = float(np.mean(pipeline.predict(X.iloc[test]) == y[test]))
            result = permutation_importance(
                pipeline,
                X.iloc[test],
                y[test],
                scoring="accuracy",
                n_repeats=n_repeats,
                random_state=rng,
            )
            for feature, importance in zip(features, result.importances_mean):
                rows.append({
                    "dataset": design.dataset,
                    "feature_set": design.feature_set,
                    "model": model,
                    "split_seed": split_seed,
                    "fold": fold,
                    "feature": feature,
                    "baseline_accuracy": baseline,
                    "importance": float(importance),
                })
    return pd.DataFrame(rows)
