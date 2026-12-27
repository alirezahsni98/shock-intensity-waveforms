"""Model pipelines and cross-validation for Stage 5.

Written 22 September 2026. Every accuracy reported in Stage 5 comes from the
evaluate function below. The scaler is the first step of the pipeline rather
than something applied beforehand, so on each fold it is fitted on the training
rows alone and the held-out rows never influence the statistics used to
transform them.

No hyperparameter is tuned anywhere in this module. The SVM runs at the
scikit-learn defaults of C=1.0 and gamma="scale", and the forest at 200 trees.
Tuning on the same events used for evaluation is a second form of leakage, and
nested cross-validation is not worth its cost at this sample size.
"""

from typing import NamedTuple

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = ("svm", "rf", "dummy")
SCHEMES = ("loocv", "stratified", "group")

N_TREES = 200
DEFAULT_N_SPLITS = 5


def make_estimator(model="svm", random_state=0):
    """Return an untrained estimator at fixed, untuned settings."""
    if model == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state)
    if model == "rf":
        return RandomForestClassifier(n_estimators=N_TREES, random_state=random_state)
    if model == "dummy":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(f"model must be one of {MODELS}, got {model!r}")


def build_pipeline(model="svm", random_state=0) -> Pipeline:
    """Return a pipeline whose first step is the scaler."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", make_estimator(model, random_state=random_state)),
        ]
    )


def make_splitter(scheme="loocv", n_splits=DEFAULT_N_SPLITS, random_state=0):
    """Return a cross-validation splitter."""
    if scheme == "loocv":
        return LeaveOneOut()
    if scheme == "stratified":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    if scheme == "group":
        return LeaveOneGroupOut()
    raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")


class Result(NamedTuple):
    """The outcome of one cross-validated run."""

    dataset: str
    feature_set: str
    model: str
    scheme: str
    random_state: int
    accuracy: float
    n_samples: int
    n_folds: int
    fold_accuracies: np.ndarray
    fold_sizes: np.ndarray
    no_information_rate: float
    y_true: np.ndarray
    y_pred: np.ndarray

    @property
    def mean_fold_accuracy(self) -> float:
        return float(np.mean(self.fold_accuracies))

    @property
    def confusion(self) -> np.ndarray:
        return confusion_matrix(self.y_true, self.y_pred, labels=[0, 1])

    def describe(self) -> str:
        return (
            f"{self.dataset}/{self.feature_set} {self.model} {self.scheme} "
            f"seed={self.random_state}: "
            f"accuracy={self.accuracy:.3f} "
            f"(floor {self.no_information_rate:.3f}, "
            f"n={self.n_samples}, folds={self.n_folds})"
        )


def evaluate(
    design,
    model="svm",
    scheme="loocv",
    random_state=0,
    n_splits=DEFAULT_N_SPLITS,
) -> Result:
    """Cross-validate one model on one design and return the pooled accuracy.

    Each event is held out exactly once, whichever scheme is used, so the
    accuracy is computed over one prediction per event rather than as an
    average of fold accuracies. That keeps the three schemes comparable even
    though their folds differ in size.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")

    X = design.X
    y = design.y

    if scheme == "group" and design.n_groups < 2:
        raise ValueError("group-aware cross-validation needs at least two groups")
    if scheme == "stratified" and int(design.class_counts.min()) < n_splits:
        raise ValueError(
            f"stratified {n_splits}-fold needs at least {n_splits} events in the "
            f"smaller class, found {int(design.class_counts.min())}"
        )

    template = build_pipeline(model, random_state=random_state)
    splitter = make_splitter(scheme, n_splits=n_splits, random_state=random_state)

    # Only the group-aware splitter uses the group vector. Passing it to the
    # others makes scikit-learn warn that it is being ignored, which trains the
    # reader to skim past warnings.
    split_groups = design.groups if scheme == "group" else None

    y_pred = np.full(len(y), -1, dtype=int)
    fold_accuracies = []
    fold_sizes = []

    for train_index, test_index in splitter.split(X, y, split_groups):
        fitted = clone(template)
        fitted.fit(X.iloc[train_index], y[train_index])
        predictions = fitted.predict(X.iloc[test_index])
        y_pred[test_index] = predictions
        fold_accuracies.append(accuracy_score(y[test_index], predictions))
        fold_sizes.append(len(test_index))

    if (y_pred == -1).any():
        raise ValueError("some events were never held out, so the run is incomplete")

    return Result(
        dataset=design.dataset,
        feature_set=design.feature_set,
        model=model,
        scheme=scheme,
        random_state=random_state,
        accuracy=float(accuracy_score(y, y_pred)),
        n_samples=len(y),
        n_folds=len(fold_sizes),
        fold_accuracies=np.asarray(fold_accuracies, dtype=float),
        fold_sizes=np.asarray(fold_sizes, dtype=int),
        no_information_rate=design.no_information_rate,
        y_true=np.asarray(y, dtype=int),
        y_pred=y_pred,
    )