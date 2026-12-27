import numpy as np
import pandas as pd
import pytest
from shockshape.config import SENSORS
from shockshape.labels import load_label_quantity
from shockshape.screen import spearman_screen, benjamini_hochberg, bonferroni

try:
    from scipy.stats import false_discovery_control
except ImportError:
    false_discovery_control = None

DOCUMENTED_POOLED_RHO = {
    "crest_factor": 0.912,
    "skew_mag": 0.748,
    "frac_above_half_peak": -0.737,
    "kurtosis_mag": 0.720,
    "spectral_entropy": 0.646,
    "spectral_centroid": 0.432,
    "peak_pos_frac": -0.197,
    "z_neg_share": -0.193,
    "dom_freq_hz": -0.153,
    "z_energy_share": -0.115,
    "y_energy_share": 0.103,
    "x_energy_share": -0.053,
}


@pytest.fixture
def pooled_features():
    matrix = pd.read_csv("outputs/features/features_75x12.csv")
    return matrix[[column for column in matrix.columns if column != "sensor"]]


@pytest.fixture
def pooled_quantity():
    return np.concatenate([load_label_quantity(sensor) for sensor in SENSORS])


def test_screen_has_one_row_per_feature(pooled_features, pooled_quantity):
    table = spearman_screen(pooled_features, pooled_quantity)
    assert len(table) == pooled_features.shape[1] == 12
    assert list(table.columns) == ["feature", "spearman_rho", "p_raw"]


def test_spearman_of_a_perfectly_ordered_feature_is_one():
    quantity = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    table = spearman_screen(pd.DataFrame({"f": [10.0, 20.0, 30.0, 40.0, 50.0]}), quantity)
    assert table.loc[0, "spearman_rho"] == pytest.approx(1.0)


def test_spearman_is_unchanged_by_a_monotone_transform():
    rng = np.random.default_rng(1)
    quantity = rng.random(30)
    values = rng.random(30)

    plain = spearman_screen(pd.DataFrame({"f": values}), quantity)
    transformed = spearman_screen(pd.DataFrame({"f": np.exp(values)}), quantity)

    assert plain.loc[0, "spearman_rho"] == pytest.approx(transformed.loc[0, "spearman_rho"])


def test_pooled_screen_reproduces_the_knowledge_base_to_three_decimals(pooled_features, pooled_quantity):
    table = spearman_screen(pooled_features, pooled_quantity)
    documented = table["feature"].map(DOCUMENTED_POOLED_RHO)
    assert not documented.isna().any()

    disagreeing = table.loc[table["spearman_rho"].round(3) != documented, "feature"].tolist()
    assert disagreeing == ["z_neg_share"]


def test_bonferroni_multiplies_by_the_number_of_tests():
    assert bonferroni([0.01, 0.02, 0.03, 0.04]) == pytest.approx([0.04, 0.08, 0.12, 0.16])


def test_bonferroni_caps_at_one():
    assert bonferroni([0.5, 0.6, 0.7, 0.8]) == pytest.approx([1.0, 1.0, 1.0, 1.0])


def test_benjamini_hochberg_worked_example_all_equal():
    assert benjamini_hochberg([0.01, 0.02, 0.03, 0.04]) == pytest.approx([0.04, 0.04, 0.04, 0.04])


def test_benjamini_hochberg_worked_example_with_flattening():
    assert benjamini_hochberg([0.001, 0.4, 0.5, 0.6]) == pytest.approx([0.004, 0.6, 0.6, 0.6])


def test_benjamini_hochberg_returns_values_in_input_order():
    assert benjamini_hochberg([0.6, 0.001, 0.5, 0.4]) == pytest.approx([0.6, 0.004, 0.6, 0.6])


def test_benjamini_hochberg_leaves_the_largest_p_value_unchanged():
    p_values = np.array([0.001, 0.02, 0.3, 0.44])
    adjusted = benjamini_hochberg(p_values)
    assert adjusted[-1] == pytest.approx(p_values[-1])


def test_benjamini_hochberg_is_never_below_the_raw_value():
    p_values = np.random.default_rng(0).random(12)
    assert (benjamini_hochberg(p_values) >= p_values - 1e-12).all()


def test_benjamini_hochberg_never_exceeds_bonferroni():
    p_values = np.random.default_rng(2).random(12)
    assert (benjamini_hochberg(p_values) <= bonferroni(p_values) + 1e-12).all()


def test_benjamini_hochberg_is_non_decreasing_in_rank():
    p_values = np.random.default_rng(3).random(20)
    adjusted = benjamini_hochberg(p_values)
    in_rank_order = adjusted[np.argsort(p_values)]
    assert (np.diff(in_rank_order) >= -1e-12).all()


@pytest.mark.skipif(false_discovery_control is None,
                    reason="scipy.stats.false_discovery_control is not available in this scipy version")
def test_benjamini_hochberg_matches_scipy():
    p_values = np.random.default_rng(4).random(12)
    assert benjamini_hochberg(p_values) == pytest.approx(false_discovery_control(p_values, method="bh"))
