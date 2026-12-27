"""Simple competitors for the Stage 5 models, threshold-free evidence and error types.

Written 29 September 2026, after the critical evaluation of 28 September, and
reviewed and corrected on the same day before any of it was used for a
project result. Until now the Stage 5 models were compared only with the
no-information rate, which says whether a model beats chance but not whether a
model is needed at all. This module holds the simplest competitor that uses the
same information.

That competitor is a best-single-feature rule. Inside each leave-one-out fold it
ranks the features by the size of their Spearman correlation with the training
labels, takes the strongest one, and calls the held-out event high if it lies on
the high side of that feature's training median, with "high side" set by the
sign of the correlation. Choosing the feature inside the fold matters: choosing
it once on all events would let the held-out event help pick the feature that
classifies it. An event exactly at the training median is called low, the same
tie rule as labels.median_split, and a tie between two features goes to the one
listed first. The permutation test for the rule repeats the whole procedure,
including the choice of feature, on every shuffled label vector, because a test
that fixed the feature would ignore the chance of picking a lucky one.

The shuffled label vectors are drawn exactly as scikit-learn's
permutation_test_score draws them: in scikit-learn 1.8.0 each shuffle is the
label vector indexed by RandomState(seed).permutation(n), drawn one after the
other. A test checks this against permutation_test_score itself, so at seed 0
the rule sees the same 999 shuffles as every Stage 6 model.

An earlier draft of this module also had a logistic regression on crest_factor
alone, with a permutation test. It was removed in review: crest_factor was
picked for it after the Stage 4 screen and the critical evaluation had looked
at all the events, and a permutation test that keeps a feature fixed cannot
account for choosing that feature from twelve on the same data. The rule above
asks the same question with the choice made inside every fold.

The second part is threshold-free evidence. The same leave-one-out loop gives
each event an out-of-fold score: the support vector machine's decision value,
the forest's predicted probability of the high class, or the rule's signed
distance from the training median in training standard deviations. From those
scores come the ROC AUC against the fixed labels and the Spearman correlation
with the logged peak, which uses the continuous severity that Stage 4 argued
for. Both pool scores from fifty models that were each trained on slightly
different data, so scores near the class boundary are not strictly comparable
across folds. My understanding is that AUC computed from pooled leave-one-out
scores can be biased in small samples, which I believe Airola et al. (2011) in
Computational Statistics & Data Analysis studied by simulation; I have not
read that paper, and it is not cited anywhere until I have. I read both numbers
as descriptions, not as tests, and they carry no p-value.

The last function turns the confusion counts that Stage 5 already wrote into an
error-type table with the recall of each class and its Clopper-Pearson
interval, because an under-called shock is the expensive error in this
application.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneOut

from shockshape.models import build_pipeline
from shockshape.validation import clopper_pearson

SCORED_MODELS = ("svm", "rf")
ERROR_COLUMNS = ["true_low", "false_high", "false_low", "true_high"]
STAGE5_SEEDS = (0, 1, 2, 3, 4)


def spearman_columns(X, y):
    """Return the Spearman correlation between every column of X and y, as a 1-D array.

    Convention: ranks use scipy's rankdata with ties given their average rank, which is how spearmanr ranks them, and
    a column that is constant gets NaN rather than a number.
    """
    ranks = rankdata(np.asarray(X, dtype=float), axis=0)
    target = rankdata(np.asarray(y, dtype=float))
    ranks = ranks - ranks.mean(axis=0)
    target = target - target.mean()
    denominator = np.sqrt((ranks ** 2).sum(axis=0) * (target ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, (ranks * target[:, None]).sum(axis=0) / denominator, np.nan)


class RuleResult(NamedTuple):
    """The out-of-fold output of the best-single-feature rule, one entry per event."""

    y_pred: np.ndarray
    scores: np.ndarray
    chosen: np.ndarray


def best_single_feature_rule(X, y):
    """Run the best-single-feature rule under leave-one-out and return its predictions, scores and chosen columns.

    Convention: in each fold the column with the largest |Spearman rho| against the training labels is chosen (the
    first listed on a tie), the held-out event is called high if sign(rho) * (x - training median) > 0, so an event at
    the median is called low, and its score is that signed distance divided by the training standard deviation.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n = len(y)
    y_pred = np.empty(n, dtype=int)
    scores = np.empty(n, dtype=float)
    chosen = np.empty(n, dtype=int)
    for i in range(n):
        train = np.arange(n) != i
        rho = spearman_columns(X[train], y[train])
        if np.all(np.isnan(rho)):
            raise ValueError(f"fold {i}: every feature is constant or the training labels are all one class")
        column = int(np.nanargmax(np.abs(rho)))
        direction = 1.0 if rho[column] >= 0 else -1.0
        distance = direction * (X[i, column] - np.median(X[train, column]))
        spread = float(np.std(X[train, column]))
        y_pred[i] = int(distance > 0)
        scores[i] = distance / spread if spread > 0 else distance
        chosen[i] = column
    return RuleResult(y_pred, scores, chosen)


def shuffled_labels(y, n_permutations, random_state=0, groups=None):
    """Yield n_permutations shuffled copies of y, drawn exactly as scikit-learn's permutation_test_score draws them.

    Convention: one RandomState seeded with random_state; each shuffle is y[rng.permutation(n)], or, with groups, a
    permutation drawn separately within each group in sorted group order, as scikit-learn 1.8.0 does it.
    """
    y = np.asarray(y)
    rng = np.random.RandomState(random_state)
    groups = None if groups is None else np.asarray(groups)
    for _ in range(n_permutations):
        if groups is None:
            indices = rng.permutation(len(y))
        else:
            indices = np.arange(len(groups))
            for group in np.unique(groups):
                mask = groups == group
                indices[mask] = rng.permutation(indices[mask])
        yield y[indices]


class RulePermutationResult(NamedTuple):
    """The outcome of a permutation test of the best-single-feature rule."""

    score: float
    permutation_scores: np.ndarray
    p_value: float
    n_permutations: int


def rule_permutation_test(X, y, n_permutations=999, random_state=0):
    """Return the rule's leave-one-out accuracy, the accuracy on every shuffled label vector, and the p-value.

    Convention: the whole rule, including the choice of feature in every fold, is rerun on each shuffle, and the
    p-value is (C + 1) / (n_permutations + 1), where C counts shuffles scoring at least as well, the same formula
    permutation_test_score uses.
    """
    y = np.asarray(y, dtype=int)
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be at least 1, got {n_permutations}")
    score = float(np.mean(best_single_feature_rule(X, y).y_pred == y))
    permutation_scores = np.array([
        np.mean(best_single_feature_rule(X, shuffled).y_pred == shuffled)
        for shuffled in shuffled_labels(y, n_permutations, random_state)
    ])
    p_value = float((np.sum(permutation_scores >= score) + 1) / (n_permutations + 1))
    return RulePermutationResult(score, permutation_scores, p_value, int(n_permutations))


class OutOfFold(NamedTuple):
    """Leave-one-out predictions and continuous scores, one per event."""

    y_pred: np.ndarray
    scores: np.ndarray


def out_of_fold(X, y, model, random_state=0):
    """Fit the Stage 5 pipeline once per leave-one-out fold and return each held-out event's prediction and score.

    Convention: the score is decision_function for the SVM and the predicted probability of class 1 for the forest,
    so a larger score always means "more likely high"; each fold refits a fresh clone of build_pipeline(model).
    """
    if model not in SCORED_MODELS:
        raise ValueError(f"model must be one of {SCORED_MODELS}, got {model!r}")
    X = pd.DataFrame(X)
    y = np.asarray(y, dtype=int)
    template = build_pipeline(model, random_state)
    y_pred = np.full(len(y), -1, dtype=int)
    scores = np.full(len(y), np.nan)
    for train, test in LeaveOneOut().split(X):
        fitted = clone(template).fit(X.iloc[train], y[train])
        y_pred[test] = fitted.predict(X.iloc[test])
        if model == "rf":
            scores[test] = fitted.predict_proba(X.iloc[test])[:, 1]
        else:
            scores[test] = fitted.decision_function(X.iloc[test])
    return OutOfFold(y_pred, scores)


def threshold_free_summary(scores, y, peaks):
    """Return (auc, rho): the ROC AUC of the scores against the labels and their Spearman rho with the logged peaks.

    Convention: descriptive only. The scores are pooled from different leave-one-out models, so neither number is a
    test and neither gets a p-value.
    """
    auc = float(roc_auc_score(np.asarray(y, dtype=int), np.asarray(scores, dtype=float)))
    rho = float(spearmanr(scores, peaks).statistic)
    return auc, rho


def error_types(y_true, y_pred):
    """Return the four confusion counts, named for the mistake as in Stage 5, as a dict.

    Convention: class 1 is high severity, so a high event predicted low is false_low, the expensive error.
    """
    true_low, false_high, false_low, true_high = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"true_low": int(true_low), "false_high": int(false_high),
            "false_low": int(false_low), "true_high": int(true_high)}


def add_recalls(table):
    """Add the recall of each class and its Clopper-Pearson interval to a table holding the four confusion counts.

    Convention: recall_high = true_high / (true_high + false_low), the share of high-severity events the model
    catches; recall_low = true_low / (true_low + false_high). Intervals come from validation.clopper_pearson.
    """
    table = table.copy()
    for name, hit, miss in (("high", "true_high", "false_low"), ("low", "true_low", "false_high")):
        hits = table[hit].astype(int).to_numpy()
        totals = hits + table[miss].astype(int).to_numpy()
        intervals = [clopper_pearson(int(h), int(t)) for h, t in zip(hits, totals)]
        table[f"recall_{name}"] = hits / totals
        table[f"recall_{name}_ci_low"] = [low for low, _ in intervals]
        table[f"recall_{name}_ci_high"] = [high for _, high in intervals]
    return table


def check_stage5_seeds(runs, seeds=STAGE5_SEEDS):
    """Raise if outputs/results/stage5_runs.csv does not hold exactly the Stage 5 seeds.

    Convention: `python run_stage5.py --seeds 0` rewrites the file with seed 0 alone, and a seed range computed from
    that file would then silently describe one seed, so anything that reports a range over seeds checks this first.
    """
    found = tuple(sorted(int(seed) for seed in pd.unique(runs["seed"])))
    if found != tuple(sorted(seeds)):
        raise ValueError(f"stage5_runs.csv holds seeds {found}, expected {tuple(sorted(seeds))}; "
                         "restore the committed file or rerun python run_stage5.py")


def error_type_table(runs, scheme="loocv", seed=0, models=("svm", "rf")):
    """Return the Stage 5 confusion counts for one scheme and seed, with each class's recall and its interval.

    Convention: `runs` is outputs/results/stage5_runs.csv as a DataFrame; the rows are kept in their Stage 5 order and
    nothing is recomputed, so the table can only differ from Stage 5 if that file changes.
    """
    rows = runs[(runs["scheme"] == scheme) & (runs["seed"] == seed) & (runs["model"].isin(models))]
    if rows.empty:
        raise ValueError(f"no Stage 5 runs for scheme={scheme!r}, seed={seed}, models={models}")
    table = rows[["dataset", "feature_set", "model", "n_samples", *ERROR_COLUMNS]].reset_index(drop=True)
    if not (table[ERROR_COLUMNS].sum(axis=1) == table["n_samples"]).all():
        raise ValueError("a confusion matrix does not account for every event")
    return add_recalls(table)
