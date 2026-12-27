"""Measure the two exposures the leakage audit left open: sensor identity in the pooled data and the label threshold.

Written 29 September 2026, after the critical evaluation of 28 September.
docs/leakage_audit.md and docs/stage5_summary.md name two exposures and leave
both unmeasured. This module turns each into a number with code the project
already has.

The first is the pooled dataset. The two loggers rode in two different cars and
sample at different rates, Top at 100 Hz and Bottom at 200 Hz, which leaves a
fingerprint in the
frequency features, and Top's events are more often high on the pooled label,
15 of 25 against 22 of 50. A pooled model could therefore score well by
recognising the sensor rather than the waveform, and a free label shuffle cannot
tell the difference, because it destroys the link between sensor and label as
well. The within-sensor test shuffles labels only among events recorded by the
same sensor, so every shuffled dataset keeps exactly as many high events on each
sensor as the real one. A model that only recognised the sensor would score as
well on those shuffles as on the real labels. It reuses the within-date
mechanism of validation.permutation_test unchanged, by handing it a design whose
groups are the sensor names instead of the dates; that function shuffles within
whatever the groups are, and the result is relabelled "within_sensors" so that
nobody reads it as a date shuffle. The sensor-only baseline says how far sensor
identity alone gets: under leave-one-out it predicts, for each held-out event,
the label most common among the training events from the same sensor, low on a
tie.

The second is the label threshold. The Stage 4 labels split each dataset at the
median of all its events, so every held-out event helped set the cut that
defines its own class. Here the cut is recomputed on the training rows of each
leave-one-out fold with labels.median_split, ties going low as before, and the
held-out event is labelled against that cut. The comparison with the fixed
labels says whether keeping the label fixed, as docs/leakage_audit.md chose to,
inflated the accuracy.

That comparison has a trap, found in review on 29 September 2026. Under
leave-one-out the two label schemes tip the training classes in opposite
directions. With fixed labels, holding out one Bottom event always leaves 24
events of its own class and 25 of the other, which is why the Stage 5 dummy
classifier scores 0 of 50. With the cut recomputed on the training rows,
holding out a low event moves the median onto the lowest high event, which
the tie rule then calls low, so the training labels become 25 low and 24 high,
tipped towards the held-out event's own class; on Top and pooled the
recomputed cut removes a one-event tilt against the held-out class. A model
that learns class proportions therefore gains a little from the fold-specific
cut whatever the features contain, and a most-frequent dummy classifier goes
from 0 to 25 of 50 on Bottom. So the fold-median accuracy is reported beside
the fixed-label accuracy for the same model, and again with class-balanced
weights (class_weight="balanced"), which remove the effect of the class
proportions, and the dummy classifier is run under both schemes to show the
size of the tilt.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut

from shockshape.datasets import load_tables
from shockshape.labels import median_split
from shockshape.models import build_pipeline
from shockshape.validation import permutation_test


def dataset_rows(dataset, labels):
    """Return the boolean mask that selects one dataset's rows from labels_75.csv, in the order load_design uses.

    Convention: "pooled" keeps all 75 rows; "top" and "bottom" keep that sensor's rows, exactly as load_design does.
    """
    if dataset == "pooled":
        return np.ones(len(labels), dtype=bool)
    if dataset in ("top", "bottom"):
        return (labels["sensor"] == dataset).to_numpy(dtype=bool)
    raise ValueError(f"dataset must be top, bottom or pooled, got {dataset!r}")


def label_quantity(dataset, labels=None):
    """Return the logged vector sums of one dataset, row-aligned with load_design, and the sensor of each row.

    Convention: read from labels_75.csv through load_tables, so the same alignment checks apply as in Stage 5.
    """
    if labels is None:
        _, labels = load_tables()
    mask = dataset_rows(dataset, labels)
    return labels.loc[mask, "vecsum_g"].to_numpy(dtype=float), labels.loc[mask, "sensor"].to_numpy(dtype=str)


def design_grouped_by_sensor(design, sensors):
    """Return the design with its groups replaced by the sensor that recorded each event.

    Convention: `sensors` must hold one name per row of the design, in the same order; the dates are dropped from the
    copy only, and the original design is not changed.
    """
    sensors = np.asarray(sensors, dtype=str)
    if len(sensors) != design.n_samples:
        raise ValueError(f"expected {design.n_samples} sensor names, got {len(sensors)}")
    return design._replace(groups=sensors)


def within_sensor_permutation_test(design, sensors, model="svm", n_permutations=999, random_state=0, n_jobs=None):
    """Run the Stage 6 permutation test with labels shuffled only among events from the same sensor.

    Convention: this is validation.permutation_test with shuffle="within_dates" on a design whose groups are the
    sensors, so model, folds, seed and p-value formula are exactly those of Stage 6; the returned result says
    shuffle="within_sensors".
    """
    grouped = design_grouped_by_sensor(design, sensors)
    result = permutation_test(grouped, model, "loocv", n_permutations, random_state, n_jobs=n_jobs,
                              shuffle="within_dates")
    return result._replace(shuffle="within_sensors")


def sensor_only_predictions(sensors, y):
    """Return leave-one-out predictions that use nothing but the sensor: the majority training label of that sensor.

    Convention: for each held-out event, count the high and low labels among the other events from the same sensor
    and predict the larger class, low on a tie, the same way ties go low elsewhere in the project.
    """
    sensors = np.asarray(sensors, dtype=str)
    y = np.asarray(y, dtype=int)
    predictions = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        same = (sensors == sensors[i]) & (np.arange(len(y)) != i)
        highs = int(np.sum(y[same] == 1))
        lows = int(np.sum(y[same] == 0))
        predictions[i] = int(highs > lows)
    return predictions


def fold_median_labels(values, train_index, test_index):
    """Return (y_train, y_test, cut) with the median cut computed on the training values alone.

    Convention: labels.median_split on the training values with ties going low, and the held-out values labelled high
    only if they lie strictly above that cut, which is the same rule applied to them.
    """
    values = np.asarray(values, dtype=float)
    y_train, cut, _ = median_split(values[train_index], tie="low")
    y_test = (values[test_index] > cut).astype(int)
    return y_train, y_test, cut


class FoldLabelResult(NamedTuple):
    """Leave-one-out with the label cut recomputed in every fold, and the same model on the fixed labels."""

    y_fixed: np.ndarray
    y_fold: np.ndarray
    y_pred: np.ndarray
    n_train_changed: np.ndarray
    cuts: np.ndarray
    y_pred_fixed: np.ndarray

    @property
    def n_correct(self) -> int:
        return int(np.sum(self.y_pred == self.y_fold))

    @property
    def n_correct_fixed(self) -> int:
        return int(np.sum(self.y_pred_fixed == self.y_fixed))

    @property
    def n_held_out_changed(self) -> int:
        return int(np.sum(self.y_fold != self.y_fixed))


def evaluate_with_fold_median_labels(X, values, model="svm", random_state=0, class_weight=None):
    """Run leave-one-out with the median cut recomputed on each training fold, and return every event's outcome.

    Convention: y_fixed is the whole-dataset median split used since Stage 4; in each fold a fresh copy of the Stage 5
    pipeline is fitted on the fold's own training labels and scored against the held-out event's fold label, and a
    second copy is fitted on the fixed training labels (y_pred_fixed), so both schemes use the same model;
    n_train_changed counts, per fold, the training labels that differ from the fixed ones. model may be "svm", "rf"
    or "dummy"; class_weight="balanced" is passed to the SVM or the forest to remove the effect of class proportions
    (see the module docstring).
    """
    X = pd.DataFrame(X)
    values = np.asarray(values, dtype=float)
    n = len(values)
    y_fixed, _, _ = median_split(values, tie="low")
    template = build_pipeline(model, random_state)
    if class_weight is not None:
        if model == "dummy":
            raise ValueError("the dummy classifier takes no class weights")
        template.set_params(clf__class_weight=class_weight)
    y_fold = np.empty(n, dtype=int)
    y_pred = np.empty(n, dtype=int)
    y_pred_fixed = np.empty(n, dtype=int)
    n_train_changed = np.empty(n, dtype=int)
    cuts = np.empty(n, dtype=float)
    for train, test in LeaveOneOut().split(X):
        y_train, y_test, cut = fold_median_labels(values, train, test)
        fitted = clone(template).fit(X.iloc[train], y_train)
        y_pred[test] = fitted.predict(X.iloc[test])
        y_pred_fixed[test] = clone(template).fit(X.iloc[train], y_fixed[train]).predict(X.iloc[test])
        y_fold[test] = y_test
        n_train_changed[test] = int(np.sum(y_train != y_fixed[train]))
        cuts[test] = cut
    return FoldLabelResult(y_fixed, y_fold, y_pred, n_train_changed, cuts, y_pred_fixed)
