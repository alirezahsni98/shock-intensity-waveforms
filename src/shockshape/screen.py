import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def spearman_screen(features, quantity):
    """Spearman rank correlation of every column of `features` against `quantity`; one row per feature.

    Convention: the screen runs against the label quantity in g, not the binary label, so the median cut throws
    nothing away. The p-values are scipy's raw two-sided values and are not corrected for the number of features
    tested; the correction is applied separately. Full reasoning in outputs/notes/stage4_decisions.md.
    """
    rows = []
    for column in features.columns:
        result = spearmanr(features[column].to_numpy(dtype=float), np.asarray(quantity, dtype=float))
        rows.append({
            "feature": column,
            "spearman_rho": float(result.statistic),
            "p_raw": float(result.pvalue),
        })
    return pd.DataFrame(rows)


def bonferroni(p_values):
    """Bonferroni-adjusted p-values for one family of tests; returns an array in the order given.

    Convention: each p-value is multiplied by the number of tests in the family and capped at 1. Comparing the
    result against alpha controls the probability of making even one false claim across the whole family.
    """
    p_values = np.asarray(p_values, dtype=float)
    return np.minimum(p_values * len(p_values), 1.0)


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values for one family of tests; returns an array in the order given.

    Convention: implemented from the 1995 step-up procedure rather than called from a library, so the arithmetic
    is visible and testable. Each sorted p-value is multiplied by the number of tests divided by its rank, the
    result is made non-decreasing down the sorted list, and it is capped at 1. Comparing against alpha controls
    the expected share of false positives among the features called significant.
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    ranks = np.arange(1, m + 1)

    scaled = p_values[order] * m / ranks
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = np.minimum(monotone, 1.0)
    return adjusted


def pairwise_spearman(features):
    """Spearman rank correlation between every pair of feature columns; returns a square DataFrame.

    Convention: this asks whether two features carry the same ordering as each other, which is a different
    question from whether either tracks the label. The matrix is symmetric with 1.0 on the diagonal.
    """
    rho, _ = spearmanr(features.to_numpy(dtype=float))
    return pd.DataFrame(rho, index=features.columns, columns=features.columns)


def pair_table(correlations, threshold=0.9):
    """Every distinct pair of features with their Spearman rho and a redundancy flag; one row per pair.

    Convention: only the upper triangle is walked, so each unordered pair appears once and no feature is paired
    with itself. The threshold is a convention, not a fact: a flagged pair marks two features that carry nearly
    the same ordering and is a candidate for dropping one of them, not an instruction to.
    """
    names = list(correlations.columns)
    rows = []
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            rho = float(correlations.loc[first, second])
            rows.append({
                "feature_a": first,
                "feature_b": second,
                "spearman_rho": rho,
                "redundant": abs(rho) >= threshold,
            })
    return pd.DataFrame(rows)
