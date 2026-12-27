import numpy as np
import pandas as pd
from shockshape.config import LABEL_VECSUM
from shockshape.io_excel import read_sheet


def load_label_quantity(sensor):
    """Return a sensor's logged 'Vector sum of all axes (g)' column as a float array, one value per event.

    Convention: this column is the label quantity for the whole project. The Shocks sheet is read with header=0,
    and its row order matches the Shock Details block order, which the Stage 1 alignment gate checks.
    """
    shocks = read_sheet(sensor, "shocks", header=0)
    return shocks[LABEL_VECSUM].to_numpy(dtype=float)


def median_split(values, tie="low"):
    """Split `values` at their own median into 0 (low) and 1 (high); returns (y, cut, n_ties).

    Convention: the cut is the median of the values passed in, so it is dataset-relative and not a physical damage
    threshold. tie="low" sends an event whose value equals the median to class 0, which is what `values > cut` does
    on its own; tie="high" sends it to class 1. The number of tied events is returned so it can be asserted rather
    than discovered later. Full reasoning in outputs/notes/stage4_decisions.md.
    """
    values = np.asarray(values, dtype=float)
    cut = float(np.median(values))
    n_ties = int(np.sum(values == cut))

    if tie == "low":
        y = (values > cut).astype(int)
    elif tie == "high":
        y = (values >= cut).astype(int)
    else:
        raise ValueError(f"tie must be 'low' or 'high', got {tie!r}")

    return y, cut, n_ties


def no_information_rate(y):
    """Return the share of the larger class in `y`: the accuracy of always predicting that one class.

    Convention: this is the floor every reported accuracy is read against. A median split makes the classes almost
    equal in size, so it sits near 0.5 by construction. See outputs/notes/stage4_decisions.md.
    """
    y = np.asarray(y)
    counts = np.bincount(y, minlength=2)
    return float(counts.max() / len(y))


def event_dates(events):
    """Return the calendar date of each event, one per event, in the order the waveforms are stored.

    Convention: the calendar date is the grouping variable for the group-aware cross-validation in Stage 5, on the
    reasoning that shocks logged on the same day may share one operational cause and so are not independent
    observations. The timestamps come from the Shock Details block headers parsed in Stage 1.
    """
    return pd.to_datetime(events["t"]).date
