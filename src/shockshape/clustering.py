"""Stage 9: do the logged peaks of each logger fall into natural groups?

Written 10 November 2026. This stage labels the events by unsupervised
learning instead of a median split, and then trains the algorithms again on
those groups. This module holds every
calculation for that stage. What is done, and the rule for reading each
result, is fixed in outputs/notes/stage9_decisions.md, which is committed
before any of this is run on my data. Stage 9 runs beside Stages 4 to 8 and
changes none of their files.

What is clustered is the natural logarithm of each logger's logged peak, the
"Vector sum of all axes (g)" in labels_75.csv, one logger at a time. The twelve
waveform features are not clustered, because a classifier trained on the
features that defined the clusters would only redraw them.

Every Gaussian mixture here is fitted by fit_mixture, with scikit-learn's
GaussianMixture, covariance_type="tied", n_init=10, random_state=0 and the
default regularisation. In one dimension "tied" means that all components share
one variance. With a separate variance per component, a component can shrink
onto a few identical peak values and make the likelihood very large, and the
bootstrap samples, drawn from a smooth distribution, would contain no such
ties, so the test would mistake ties for groups. With one shared variance the
components divide the events at a single cut point, so "high" always means
"above the cut".

The decision rule needs two tests to reject one group. The dip test comes from
the diptest package, with its default p-value, which is interpolated from a
table of critical values computed for a uniform distribution and involves no
random numbers. The likelihood-ratio test compares a two-component with a
one-component mixture, and its null distribution comes from a parametric
bootstrap: samples of the same size drawn from one skew-normal distribution
fitted to the logger's log peaks, so that skew alone is part of the null. The
usual chi-square reference for this statistic is not valid for mixtures, which
is why the null is simulated. The skew-normal is fitted with scipy twice: once
with scipy's own starting values, which in scipy 1.17.1 are the
method-of-moments values with the sample skewness clipped to plus or minus
0.99 (I read this in the installed source), and once starting from zero skew
at the sample mean and standard deviation. The fit with the higher
log-likelihood is kept. If neither gives a finite log-likelihood, the
likelihood-ratio test cannot be computed and the rule cannot say "groups".

Every random number comes from NumPy's default generator seeded with a list of
whole numbers that names the analysis (for example [0, 3, 17] for replicate 17
of simulation cell 3), and every seed is fixed before any work is handed to
other processor cores, so the results do not depend on how many cores are used.
The shuffles of the retraining permutation test are drawn by
benchmarks.shuffled_labels, so at seed 0 they are the same 999 permutations that
every Stage 6 and Stage 8 permutation test used.

The label of the retraining analysis still comes from the peak of the same 40
samples the features are computed from. Fitting the mixture inside each fold
stops the cut from leaking between folds, but it does not remove that
circularity.
"""

import operator
import warnings
from typing import NamedTuple

import diptest
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import LeaveOneOut

from shockshape.benchmarks import error_types, shuffled_labels
from shockshape.controls import QUANTISATION_STEP_G
from shockshape.exposures import label_quantity
from shockshape.models import build_pipeline
from shockshape.validation import clopper_pearson

COVARIANCE_TYPE = "tied"
N_INIT = 10
MIXTURE_RANDOM_STATE = 0
MAX_COMPONENTS = 4

ALPHA = 0.05
N_BOOTSTRAP = 999
N_REPLICATES = 200
SEPARATIONS = (2, 3, 4)
N_RESAMPLES = 200
JACCARD_STABLE = 0.75

TRIGGER_G = 2.0
RANGE_END_STEPS = (128, -127)
NULLS = ("skewnorm", "exponential")
LOGGERS = ("bottom", "top")


def log_peaks(logger, labels=None):
    """Return one logger's logged peaks as natural logarithms, in the row order of load_design.

    Convention: the peaks come from labels_75.csv through exposures.label_quantity, so the same alignment checks apply
    as in Stages 5 to 8; every peak must lie above the 2 g trigger, or the file is not what this stage expects.
    """
    if logger not in LOGGERS:
        raise ValueError(f"logger must be one of {LOGGERS}, got {logger!r}")
    peaks, _ = label_quantity(logger, labels)
    if not np.all(peaks > TRIGGER_G):
        raise ValueError(f"{logger}: some logged peaks are not above the {TRIGGER_G} g trigger")
    return np.log(peaks)


def fit_mixture(values, n_components):
    """Fit a Gaussian mixture with n_components to one-dimensional values and return the fitted model.

    Convention: covariance_type="tied" (one shared variance), n_init=10, random_state=0 and scikit-learn's default
    reg_covar, the settings fixed in the pre-registration; every mixture in Stage 9 is fitted here. scikit-learn's
    ConvergenceWarning is silenced because the bootstrap would print it thousands of times; whether a fit converged is
    kept in the model's converged_ attribute, and the jobs count the fits that did not.
    """
    n_components = operator.index(n_components)
    values = np.asarray(values, dtype=float).reshape(-1, 1)
    model = GaussianMixture(n_components=n_components, covariance_type=COVARIANCE_TYPE, n_init=N_INIT,
                            random_state=MIXTURE_RANDOM_STATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(values)


def total_log_likelihood(model, values):
    """Return the summed log-likelihood of the values under a fitted mixture.

    Convention: scikit-learn's score() is the mean log-likelihood per sample, so it is multiplied by the number of
    values.
    """
    values = np.asarray(values, dtype=float).reshape(-1, 1)
    return float(model.score(values) * len(values))


def n_parameters(n_components):
    """Return the number of free parameters of a one-dimensional tied mixture with n_components.

    Convention: n_components means, one shared variance and n_components - 1 free weights, so 2 * n_components.
    """
    return 2 * operator.index(n_components)


class Statistic(NamedTuple):
    """The likelihood-ratio statistic of one sample, and whether both fits converged."""

    value: float
    converged: bool


def lr_statistic(values):
    """Return twice the gain in log-likelihood from one to two mixture components, and whether both fits converged.

    Convention: both mixtures come from fit_mixture. The value is not clipped at zero: the two-component fit should
    never be worse, and a small negative value would show that it was not, so it is kept as it is.
    """
    one = fit_mixture(values, 1)
    two = fit_mixture(values, 2)
    value = 2.0 * (total_log_likelihood(two, values) - total_log_likelihood(one, values))
    return Statistic(float(value), bool(one.converged_ and two.converged_))


def information_criteria(values, max_components=MAX_COMPONENTS):
    """Return BIC and ICL for 1 to max_components components as a DataFrame, for description only.

    Convention: BIC is scikit-learn's bic(), which is -2 log L + p log n with p from n_parameters; ICL is BIC plus
    2 times the classification entropy -sum(t log t) over events and components, where t are the posterior
    probabilities and 0 log 0 counts as 0. Lower is better for both.
    """
    values = np.asarray(values, dtype=float)
    rows = []
    for k in range(1, operator.index(max_components) + 1):
        model = fit_mixture(values, k)
        posterior = model.predict_proba(values.reshape(-1, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(posterior > 0, posterior * np.log(posterior), 0.0)
        entropy = float(-terms.sum())
        bic = float(model.bic(values.reshape(-1, 1)))
        rows.append({"n_components": k, "n_parameters": n_parameters(k),
                     "log_likelihood": total_log_likelihood(model, values), "bic": bic,
                     "classification_entropy": entropy, "icl": bic + 2.0 * entropy,
                     "converged": bool(model.converged_)})
    return pd.DataFrame(rows)


def dip_test(values):
    """Return Hartigans' dip statistic and its p-value as (dip, p).

    Convention: diptest.diptest with its defaults, so the p-value is linearly interpolated from the package's table of
    critical values, which assumes a uniform distribution under the null; no random numbers are used.
    """
    dip, p_value = diptest.diptest(np.asarray(values, dtype=float))
    return float(dip), float(p_value)


class SkewNormalFit(NamedTuple):
    """A skew-normal fitted by maximum likelihood, or ok=False if no start gave a finite log-likelihood."""

    ok: bool
    a: float
    loc: float
    scale: float
    log_likelihood: float
    start: str


def fit_skewnorm(values):
    """Fit a skew-normal to the values from two starting points and return the fit with the higher log-likelihood.

    Convention: start "scipy" is scipy.stats.skewnorm.fit with its own method-of-moments start; start "zero_skew" is
    a = 0 at the sample mean and standard deviation. A start that raises or gives a non-finite log-likelihood is
    discarded; if both are discarded the result has ok=False and NaN parameters. On a tie the scipy start is kept.
    """
    values = np.asarray(values, dtype=float)
    candidates = []
    for name in ("scipy", "zero_skew"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if name == "scipy":
                    a, loc, scale = stats.skewnorm.fit(values)
                else:
                    a, loc, scale = stats.skewnorm.fit(values, 0.0, loc=float(np.mean(values)),
                                                       scale=float(np.std(values)))
                log_likelihood = float(np.sum(stats.skewnorm.logpdf(values, a, loc, scale)))
        except (ValueError, FloatingPointError, RuntimeError):
            continue
        if np.isfinite(log_likelihood) and np.isfinite([a, loc, scale]).all() and scale > 0:
            candidates.append(SkewNormalFit(True, float(a), float(loc), float(scale), log_likelihood, name))
    if not candidates:
        return SkewNormalFit(False, np.nan, np.nan, np.nan, np.nan, "none")
    return max(candidates, key=lambda fit: fit.log_likelihood)


def share_below_trigger(fit, trigger_g=TRIGGER_G):
    """Return the probability that the fitted skew-normal puts below log(trigger_g), which real peaks cannot reach.

    Convention: computed from the fitted distribution, not from draws; NaN if the fit failed.
    """
    if not fit.ok:
        return np.nan
    return float(stats.skewnorm.cdf(np.log(trigger_g), fit.a, fit.loc, fit.scale))


def exponential_null_scale(values, trigger_g=TRIGGER_G):
    """Return the maximum-likelihood mean of an exponential distribution of the log peak above log(trigger_g).

    Convention: the sensitivity null is log(trigger_g) plus an exponential variable; its maximum-likelihood mean is the
    average distance of the log peaks above log(trigger_g).
    """
    excess = np.asarray(values, dtype=float) - np.log(trigger_g)
    if np.any(excess <= 0):
        raise ValueError("every value must lie above log(trigger_g)")
    return float(np.mean(excess))


def null_sampler(values, null="skewnorm", trigger_g=TRIGGER_G):
    """Fit the named single-group null to the values and return (sampler, description).

    Convention: sampler(rng, n) draws n values from the fitted null with the given NumPy generator, or is None if the
    skew-normal fit failed; description is a dict of the fitted parameters, written into the results.
    """
    if null == "skewnorm":
        fit = fit_skewnorm(values)
        description = {"null": null, "fit_ok": fit.ok, "a": fit.a, "loc": fit.loc, "scale": fit.scale,
                       "null_log_likelihood": fit.log_likelihood, "start": fit.start,
                       "share_below_trigger": share_below_trigger(fit, trigger_g)}
        if not fit.ok:
            return None, description

        def sampler(rng, n):
            return stats.skewnorm.rvs(fit.a, fit.loc, fit.scale, size=n, random_state=rng)

        return sampler, description
    if null == "exponential":
        scale = exponential_null_scale(values, trigger_g)
        threshold = float(np.log(trigger_g))
        description = {"null": null, "fit_ok": True, "a": np.nan, "loc": threshold, "scale": scale,
                       "null_log_likelihood": float(np.sum(stats.expon.logpdf(values, threshold, scale))),
                       "start": "closed_form", "share_below_trigger": 0.0}

        def sampler(rng, n):
            return threshold + rng.exponential(scale, size=n)

        return sampler, description
    raise ValueError(f"null must be one of {NULLS}, got {null!r}")


class BootstrapResult(NamedTuple):
    """The parametric-bootstrap likelihood-ratio test of one sample."""

    statistic: float
    statistic_converged: bool
    bootstrap: np.ndarray
    n_not_converged: int
    n_at_least_as_large: int
    p_value: float
    null: dict


def bootstrap_lr_test(values, null="skewnorm", n_bootstrap=N_BOOTSTRAP, seed=(0,), n_jobs=None):
    """Run the parametric-bootstrap likelihood-ratio test of one against two components and return the result.

    Convention: the null is fitted once to the values by null_sampler; bootstrap sample b is drawn with
    np.random.default_rng([*seed, b]) and refitted with lr_statistic, exactly as the real values are; the p-value is
    (C + 1) / (n_bootstrap + 1), where C counts bootstrap statistics at least as large as the real one. If the
    skew-normal fit fails, nothing is drawn and the p-value is NaN, which the decision rule never reads as a rejection.
    """
    values = np.asarray(values, dtype=float)
    n_bootstrap = operator.index(n_bootstrap)
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be at least 1, got {n_bootstrap}")
    seed = list(seed)
    real = lr_statistic(values)
    sampler, description = null_sampler(values, null)
    if sampler is None:
        return BootstrapResult(real.value, real.converged, np.array([]), 0, 0, np.nan, description)

    def one(b):
        return lr_statistic(sampler(np.random.default_rng([*seed, b]), len(values)))

    results = Parallel(n_jobs=n_jobs)(delayed(one)(b) for b in range(n_bootstrap))
    bootstrap = np.array([r.value for r in results])
    n_not_converged = int(sum(not r.converged for r in results))
    count = int(np.sum(bootstrap >= real.value))
    return BootstrapResult(real.value, real.converged, bootstrap, n_not_converged, count,
                           float((count + 1) / (n_bootstrap + 1)), description)


def rejects(p_value, alpha=ALPHA):
    """Return True if a p-value rejects at level alpha (p <= alpha), and False for a NaN p-value.

    Convention: "at most alpha", as in Stages 6 and 8; a test that could not be computed never counts as a rejection.
    """
    return bool(np.isfinite(p_value) and p_value <= alpha)


def decision_rule(values, n_bootstrap=N_BOOTSTRAP, seed=(0,), alpha=ALPHA, n_jobs=None):
    """Apply the registered decision rule to one sample and return (result, bootstrap statistics).

    Convention: result is a dict with both tests and the verdict; "groups" only if the dip test and the skew-normal bootstrap likelihood-ratio test both reject at alpha;
    if the skew-normal fit fails, the verdict is no groups and fit_ok is False.
    """
    dip, p_dip = dip_test(values)
    lr = bootstrap_lr_test(values, "skewnorm", n_bootstrap, seed, n_jobs)
    return {"n": int(len(values)), "dip": dip, "p_dip": p_dip, "lr": lr.statistic,
            "lr_converged": lr.statistic_converged, "n_bootstrap": n_bootstrap,
            "n_at_least_as_large": lr.n_at_least_as_large, "p_lr": lr.p_value,
            "n_bootstrap_not_converged": lr.n_not_converged, **lr.null,
            "dip_rejects": rejects(p_dip, alpha), "lr_rejects": rejects(lr.p_value, alpha),
            "groups": rejects(p_dip, alpha) and rejects(lr.p_value, alpha)}, lr.bootstrap


def alternative_parameters(mean, sd, separation):
    """Return (lower mean, upper mean, shared sd) of the two-group alternative with the given separation.

    Convention: the groups have equal weights and a shared standard deviation sigma, their means are mean +/- d sigma / 2,
    and sigma = sd / sqrt(1 + d^2 / 4), so the mixture has the same overall standard deviation as the logger.
    """
    sigma = float(sd / np.sqrt(1.0 + separation ** 2 / 4.0))
    return float(mean - separation * sigma / 2.0), float(mean + separation * sigma / 2.0), sigma


def simulation_cells(values_by_logger, separations=SEPARATIONS):
    """Return the registered simulation cells as a list of dicts, one per logger and case, in a fixed order.

    Convention: each logger keeps its own sample size; case "single" draws from the skew-normal fitted to that logger,
    and case "d=<d>" from alternative_parameters with the logger's mean and np.std of its log peaks (dividing by n).
    The order (loggers in LOGGERS order, then single, d=2, d=3, d=4) fixes each cell's index and so its seeds.
    """
    cells = []
    for logger in LOGGERS:
        values = np.asarray(values_by_logger[logger], dtype=float)
        fit = fit_skewnorm(values)
        mean, sd = float(np.mean(values)), float(np.std(values))
        cells.append({"logger": logger, "n": len(values), "case": "single", "separation": np.nan,
                      "a": fit.a, "loc": fit.loc, "scale": fit.scale, "fit_ok": fit.ok,
                      "lower_mean": np.nan, "upper_mean": np.nan, "sigma": np.nan})
        for d in separations:
            low, high, sigma = alternative_parameters(mean, sd, d)
            cells.append({"logger": logger, "n": len(values), "case": f"d={d}", "separation": float(d),
                          "a": np.nan, "loc": np.nan, "scale": np.nan, "fit_ok": True,
                          "lower_mean": low, "upper_mean": high, "sigma": sigma})
    for index, cell in enumerate(cells):
        cell["cell"] = index
    return cells


def draw_cell_sample(cell, rng):
    """Draw one simulated sample for a simulation cell with the given generator.

    Convention: case "single" uses the cell's skew-normal; the alternatives give each value to the upper group with
    probability one half and then draw it from that group's normal distribution.
    """
    n = int(cell["n"])
    if cell["case"] == "single":
        if not cell["fit_ok"]:
            raise ValueError(f"cell {cell['cell']}: the logger's skew-normal fit failed, so there is no null to draw from")
        return stats.skewnorm.rvs(cell["a"], cell["loc"], cell["scale"], size=n, random_state=rng)
    upper = rng.random(n) < 0.5
    centres = np.where(upper, cell["upper_mean"], cell["lower_mean"])
    return centres + cell["sigma"] * rng.standard_normal(n)


def simulate_replicate(cell, replicate, n_bootstrap=N_BOOTSTRAP, random_state=0):
    """Run the whole decision rule on one simulated sample and return its result as a dict.

    Convention: the sample is drawn with default_rng([random_state, cell, replicate]) and the rule's bootstrap uses the
    seed (random_state, cell, replicate, 1); the bootstrap runs on one core, because the replicates are what is spread
    across cores.
    """
    rng = np.random.default_rng([random_state, int(cell["cell"]), int(replicate)])
    values = draw_cell_sample(cell, rng)
    result, _ = decision_rule(values, n_bootstrap, seed=(random_state, int(cell["cell"]), int(replicate), 1),
                              n_jobs=None)
    return {"cell": int(cell["cell"]), "logger": cell["logger"], "case": cell["case"], "replicate": int(replicate),
            **{k: result[k] for k in ("n", "dip", "p_dip", "lr", "p_lr", "n_bootstrap", "fit_ok",
                                      "dip_rejects", "lr_rejects", "groups")}}


def run_simulation(cells, n_replicates=N_REPLICATES, n_bootstrap=N_BOOTSTRAP, random_state=0, n_jobs=None):
    """Run every replicate of every cell and return (replicates, summary) as two DataFrames.

    Convention: replicates are spread across n_jobs cores; a replicate whose skew-normal fit fails counts as "no
    groups"; the summary gives, per cell, how often the rule said "groups" with its 95 % Clopper-Pearson interval, how
    often each test rejected on its own, and how many fits failed.
    """
    tasks = [(cell, r) for cell in cells for r in range(operator.index(n_replicates))]
    rows = Parallel(n_jobs=n_jobs)(delayed(simulate_replicate)(cell, r, n_bootstrap, random_state)
                                   for cell, r in tasks)
    replicates = pd.DataFrame(rows)
    summary = []
    for cell in cells:
        part = replicates[replicates["cell"] == cell["cell"]]
        n_groups = int(part["groups"].sum())
        low, high = clopper_pearson(n_groups, len(part))
        summary.append({**{k: cell[k] for k in ("cell", "logger", "n", "case", "separation")},
                        "n_replicates": len(part), "n_bootstrap": int(n_bootstrap), "n_groups": n_groups,
                        "rate_groups": n_groups / len(part), "ci_low": low, "ci_high": high,
                        "n_dip_rejects": int(part["dip_rejects"].sum()),
                        "n_lr_rejects": int(part["lr_rejects"].sum()),
                        "n_fit_failed": int((~part["fit_ok"].astype(bool)).sum())})
    return replicates, pd.DataFrame(summary)


class ClusterLabels(NamedTuple):
    """Two-group labels from one mixture: 1 for the component with the higher mean, 0 for the other."""

    fitted: np.ndarray
    assigned: np.ndarray
    cut: float
    lower_mean: float
    upper_mean: float
    sigma: float
    upper_weight: float


def cluster_labels(fit_values, assign_values=None):
    """Fit a two-component mixture to fit_values and label them, and assign_values, by the higher posterior.

    Convention: fit_mixture with two components; label 1 ("high") is the component with the higher mean, the first
    listed on a tie. With one shared variance the posterior changes sides at one point, returned as cut:
    (m0 + m1) / 2 + sigma^2 log(w0 / w1) / (m1 - m0). It is reported, not used: the labels come from predict.
    """
    fit_values = np.asarray(fit_values, dtype=float)
    assign_values = fit_values if assign_values is None else np.asarray(assign_values, dtype=float)
    model = fit_mixture(fit_values, 2)
    means = model.means_.ravel()
    weights = model.weights_.ravel()
    variance = float(np.ravel(model.covariances_)[0])
    high = int(np.argmax(means))
    low = 1 - high
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = float((means[0] + means[1]) / 2.0 + variance * np.log(weights[low] / weights[high])
                    / (means[high] - means[low]))
    fitted = (model.predict(fit_values.reshape(-1, 1)) == high).astype(int)
    assigned = (model.predict(assign_values.reshape(-1, 1)) == high).astype(int)
    return ClusterLabels(fitted, assigned, cut, float(means[low]), float(means[high]), float(np.sqrt(variance)),
                         float(weights[high]))


class ConstantClassifier:
    """Predicts one class for every event; used in a fold whose training labels hold only one class."""

    def __init__(self, label):
        self.label = int(label)

    def predict(self, X):
        return np.full(len(X), self.label, dtype=int)


def fit_or_constant(template, X_train, y_train):
    """Fit a fresh copy of the template, or return a ConstantClassifier if the training labels hold one class.

    Convention: the registered rule for a fold with one group: that fold predicts the one class present. Returns
    (model, single_class).
    """
    y_train = np.asarray(y_train, dtype=int)
    classes = np.unique(y_train)
    if len(classes) == 1:
        return ConstantClassifier(classes[0]), True
    return clone(template).fit(X_train, y_train), False


class FoldClusterResult(NamedTuple):
    """Leave-one-out with the two-group mixture refitted on every training fold."""

    y_fold: np.ndarray
    y_pred: np.ndarray
    single_class: np.ndarray
    cuts: np.ndarray

    @property
    def n_correct(self) -> int:
        return int(np.sum(self.y_pred == self.y_fold))

    @property
    def n_single_class_folds(self) -> int:
        return int(np.sum(self.single_class))

    @property
    def floor(self) -> float:
        counts = np.bincount(self.y_fold, minlength=2)
        return float(counts.max() / counts.sum())


def evaluate_with_fold_cluster_labels(X, values, model="svm", random_state=0):
    """Run leave-one-out with cluster labels made inside each fold, and return every held-out event's outcome.

    Convention: in each fold, cluster_labels is fitted on the training log peaks alone, which labels the training
    events and the held-out event; a fresh copy of the Stage 5 pipeline (build_pipeline) is fitted on the training
    rows, or the fold predicts its one class (fit_or_constant). model may be "svm", "rf" or "dummy".
    """
    X = pd.DataFrame(X)
    values = np.asarray(values, dtype=float)
    n = len(values)
    if len(X) != n:
        raise ValueError(f"X has {len(X)} rows but there are {n} peaks")
    template = build_pipeline(model, random_state)
    y_fold = np.empty(n, dtype=int)
    y_pred = np.empty(n, dtype=int)
    single_class = np.zeros(n, dtype=bool)
    cuts = np.empty(n, dtype=float)
    for train, test in LeaveOneOut().split(X):
        labels = cluster_labels(values[train], values[test])
        fitted, single_class[test] = fit_or_constant(template, X.iloc[train], labels.fitted)
        y_pred[test] = fitted.predict(X.iloc[test])
        y_fold[test] = labels.assigned
        cuts[test] = labels.cut
    return FoldClusterResult(y_fold, y_pred, single_class, cuts)


class ClusterPermutationResult(NamedTuple):
    """The permutation test of the retraining on cluster labels."""

    result: FoldClusterResult
    score: float
    permutation_scores: np.ndarray
    single_class_folds: np.ndarray
    n_at_least_as_good: int
    p_value: float


def cluster_permutation_test(X, values, model="svm", n_permutations=999, random_state=0, n_jobs=None):
    """Shuffle the log peaks among the events, rerun everything including the in-fold mixtures, and return the test.

    Convention: shuffle i is the i-th draw of benchmarks.shuffled_labels(values, n_permutations, random_state), the same
    draws as every Stage 6 and Stage 8 test at seed 0; each shuffle goes through evaluate_with_fold_cluster_labels, so
    a fold with one group is handled exactly as in the real run; p = (C + 1) / (n_permutations + 1), where C counts
    shuffles scoring at least as well. single_class_folds holds the number of such folds in each shuffle.
    """
    n_permutations = operator.index(n_permutations)
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be at least 1, got {n_permutations}")
    values = np.asarray(values, dtype=float)
    real = evaluate_with_fold_cluster_labels(X, values, model, random_state)
    score = real.n_correct / len(values)
    shuffles = list(shuffled_labels(values, n_permutations, random_state))

    def one(shuffled):
        result = evaluate_with_fold_cluster_labels(X, shuffled, model, random_state)
        return result.n_correct / len(shuffled), result.n_single_class_folds

    outcomes = Parallel(n_jobs=n_jobs)(delayed(one)(shuffled) for shuffled in shuffles)
    permutation_scores = np.array([s for s, _ in outcomes], dtype=float)
    single = np.array([c for _, c in outcomes], dtype=int)
    count = int(np.sum(permutation_scores >= score))
    return ClusterPermutationResult(real, float(score), permutation_scores, single, count,
                                    float((count + 1) / (n_permutations + 1)))


def recall_columns(y_true, y_pred):
    """Return the four confusion counts and each class's recall with its Clopper-Pearson interval, as a dict.

    Convention: the counts and names are benchmarks.error_types; a class with no held-out events gets NaN recall,
    because an interval out of zero events does not exist.
    """
    counts = error_types(y_true, y_pred)
    out = dict(counts)
    for name, hit, miss in (("high", "true_high", "false_low"), ("low", "true_low", "false_high")):
        total = counts[hit] + counts[miss]
        if total == 0:
            out.update({f"recall_{name}": np.nan, f"recall_{name}_ci_low": np.nan, f"recall_{name}_ci_high": np.nan})
        else:
            low, high = clopper_pearson(counts[hit], total)
            out.update({f"recall_{name}": counts[hit] / total, f"recall_{name}_ci_low": low,
                        f"recall_{name}_ci_high": high})
    return out


def stability(values, n_resamples=N_RESAMPLES, seed=(0,)):
    """Return the mean bootstrap Jaccard similarity of each of the two groups, as a DataFrame with one row per group.

    Convention: the groups come from cluster_labels on all values. Resample r draws len(values) events with replacement
    with default_rng([*seed, r]) and refits the mixture on the drawn values; only the distinct events drawn are
    compared. For each original group, the Jaccard similarity (events in both / events in either) with each resample
    group is computed and the largest kept; a resample that holds no event of that group is skipped for that group.
    A mean below 0.75 is reported as unstable.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    original = cluster_labels(values).fitted
    jaccards = {0: [], 1: []}
    for r in range(operator.index(n_resamples)):
        rng = np.random.default_rng([*seed, r])
        drawn = rng.integers(0, n, size=n)
        model = fit_mixture(values[drawn], 2)
        distinct = np.unique(drawn)
        resample_labels = model.predict(values[distinct].reshape(-1, 1))
        for group in (0, 1):
            members = set(distinct[original[distinct] == group])
            if not members:
                continue
            best = 0.0
            for component in np.unique(resample_labels):
                other = set(distinct[resample_labels == component])
                best = max(best, len(members & other) / len(members | other))
            jaccards[group].append(best)
    rows = []
    for group in (0, 1):
        scores = np.asarray(jaccards[group], dtype=float)
        mean = float(scores.mean()) if len(scores) else np.nan
        rows.append({"group": "high" if group == 1 else "low", "n_events": int(np.sum(original == group)),
                     "n_resamples_used": int(len(scores)), "mean_jaccard": mean,
                     "stable": bool(np.isfinite(mean) and mean >= JACCARD_STABLE)})
    return pd.DataFrame(rows)


def range_end_events(events, step=QUANTISATION_STEP_G, ends=RANGE_END_STEPS):
    """Return a boolean array: True for each event with at least one axis sample at the end of the recorded range.

    Convention: every sample is converted to whole amplitude steps of 0.192 g by rounding; an event is at the range
    end if any of its x, y or z samples is at or beyond +128 or -127 steps, the largest readings in the Shocks sheet.
    """
    top, bottom = ends
    steps = np.rint(np.stack([events["x"], events["y"], events["z"]], axis=-1) / step)
    return np.any((steps >= top) | (steps <= bottom), axis=(1, 2))


def describe_log_peaks(values):
    """Return the registered description of one logger's log peaks as a dict.

    Convention: skewness is scipy.stats.skew with bias=True, as for the features in Stage 2; tied_events counts events
    whose logged value equals at least one other event's value, compared on the peaks in g rounded to the 0.01 g of
    the logged column.
    """
    values = np.asarray(values, dtype=float)
    peaks = np.round(np.exp(values), 2)
    _, counts = np.unique(peaks, return_counts=True)
    return {"n": int(len(values)), "min_g": float(peaks.min()), "max_g": float(peaks.max()),
            "min_log": float(values.min()), "max_log": float(values.max()),
            "mean_log": float(np.mean(values)), "sd_log": float(np.std(values)),
            "skewness_log": float(stats.skew(values, bias=True)),
            "distinct_values": int(len(counts)), "tied_events": int(counts[counts > 1].sum()),
            "largest_tie": int(counts.max())}


def comparison_table(values, y_median):
    """Return the cross-table of median-split labels against cluster labels from one mixture on all events.

    Convention: y_median is the committed y_sensor column of labels_75.csv, not recomputed; the cluster labels are
    cluster_labels(values).fitted; agree counts the events with the same label under both.
    """
    y_median = np.asarray(y_median, dtype=int)
    clusters = cluster_labels(values).fitted
    rows = []
    for m in (0, 1):
        for c in (0, 1):
            rows.append({"median_label": m, "cluster_label": c,
                         "n_events": int(np.sum((y_median == m) & (clusters == c)))})
    return pd.DataFrame(rows), int(np.sum(y_median == clusters))
