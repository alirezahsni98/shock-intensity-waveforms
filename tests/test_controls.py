"""Tests for the gravity and null-shape controls in shockshape.controls.

Written 29 September 2026 and extended in review the same day. Almost every test
builds a synthetic event whose right answer is known in advance: a resting
vector plus a short spike, where the median must return the resting vector
exactly, an event that starts in free fall, where only the quiet-sample median
finds gravity, or a scaled copy of one form, where every feature must stay
constant unless gravity or rounding is added. The tests that touch real files
check the Inclination sheet, the 0.192 g amplitude step, that the primary
estimator never needs its fallback on the real waveforms, and the row alignment
of the gravity-removed table; none of them looks at a result.
"""

import numpy as np
import pandas as pd
import pytest

from shockshape.config import BOTTOM, N_SAMPLES, SENSORS, TOP
from shockshape.controls import (
    NULL_SHAPE_VARIANTS,
    PRIMARY_REST_METHOD,
    QUANTISATION_STEP_G,
    SCREENED_FEATURES,
    all_features,
    gravity_removed_features,
    load_gravity_removed_design,
    null_shape_correlations,
    null_shape_reading,
    null_shape_set,
    read_inclination,
    remove_gravity,
    resting_diagnostics,
    resting_estimate,
    resting_vector,
    scale_for_peak,
    spearman_or_nan,
    stack_axes,
    summarise_null_shape,
    within_date_angles,
)
from shockshape.datasets import FEATURE_COLUMNS, load_design
from shockshape.features import load_waveforms, time_domain_features
from shockshape.io_excel import read_sheet
from shockshape.parse import magnitude
from shockshape.spectral import spectral_features

GRAVITY = np.array([0.1, 0.2, -1.0])


def make_events(xyz, fs=200.0):
    """Wrap an (n_events, n_samples, 3) array in the dict shape parse_sensor returns."""
    xyz = np.asarray(xyz, dtype=float)
    return {"x": xyz[..., 0], "y": xyz[..., 1], "z": xyz[..., 2], "fs": fs,
            "t": np.arange(xyz.shape[0])}


def resting_event_with_spike(rest=GRAVITY, spike_at=(9, 10, 11), spike=(5.0, -3.0, 20.0)):
    event = np.tile(np.asarray(rest, dtype=float), (N_SAMPLES, 1))
    for k in spike_at:
        event[k] = spike
    return event


def test_window_median_recovers_the_resting_vector_under_a_short_spike():
    events = make_events([resting_event_with_spike()])
    np.testing.assert_allclose(resting_vector(events, "window_median"), [GRAVITY], atol=1e-12)


def test_first_median_uses_only_the_first_samples():
    event = np.tile([0.0, 0.0, -1.0], (N_SAMPLES, 1))
    event[5:] = [0.0, 0.0, 1.0]
    events = make_events([event])
    np.testing.assert_allclose(resting_vector(events, "first_median", n_first=5), [[0, 0, -1]], atol=1e-12)
    np.testing.assert_allclose(resting_vector(events, "window_median"), [[0, 0, 1]], atol=1e-12)


def test_before_peak_median_uses_the_samples_before_the_peak():
    event = np.tile(GRAVITY, (N_SAMPLES, 1))
    event[10] = [0.0, 0.0, 12.0]
    event[11:] = [0.0, 0.0, 1.0]
    events = make_events([event])
    np.testing.assert_allclose(resting_vector(events, "before_peak_median"), [GRAVITY], atol=1e-12)


@pytest.mark.parametrize("n_first", [0, N_SAMPLES + 1])
def test_first_median_refuses_an_impossible_sample_count(n_first):
    with pytest.raises(ValueError):
        resting_vector(make_events([resting_event_with_spike()]), "first_median", n_first=n_first)


def test_an_unknown_method_raises():
    with pytest.raises(ValueError):
        resting_vector(make_events([resting_event_with_spike()]), "inclination")


def test_removing_gravity_leaves_zero_at_rest_and_the_spike_minus_gravity():
    events = make_events([resting_event_with_spike()])
    removed = remove_gravity(events, resting_vector(events))
    mag = magnitude(removed)[0]
    assert np.all(mag[[k for k in range(N_SAMPLES) if k not in (9, 10, 11)]] == 0.0)
    np.testing.assert_allclose(stack_axes(removed)[0, 10], np.array([5.0, -3.0, 20.0]) - GRAVITY, atol=1e-12)


def test_removing_gravity_keeps_the_other_keys_and_leaves_the_input_alone():
    events = make_events([resting_event_with_spike()])
    before = events["z"].copy()
    removed = remove_gravity(events, resting_vector(events))
    assert removed["fs"] == events["fs"]
    assert np.array_equal(removed["t"], events["t"])
    assert np.array_equal(events["z"], before)


def test_removing_gravity_refuses_a_mismatched_rest_array():
    events = make_events([resting_event_with_spike(), resting_event_with_spike()])
    with pytest.raises(ValueError):
        remove_gravity(events, np.zeros((1, 3)))


def test_all_features_come_in_the_stage_five_column_order():
    events = make_events([resting_event_with_spike(), resting_event_with_spike(spike=(1, 2, -9))])
    assert list(all_features(events).columns) == FEATURE_COLUMNS


def test_gravity_removed_features_equal_the_project_features_of_the_subtracted_signal():
    rng = np.random.default_rng(0)
    xyz = rng.normal(0, 0.3, (3, N_SAMPLES, 3)) + GRAVITY
    xyz[:, 9] += [2.0, -1.0, 8.0]
    events = make_events(xyz)
    features, rest = gravity_removed_features(events)
    subtracted = make_events(xyz - rest[:, None, :])
    by_hand = pd.concat([time_domain_features(subtracted), spectral_features(subtracted)], axis=1)
    pd.testing.assert_frame_equal(features, by_hand[FEATURE_COLUMNS])


def test_scale_with_gravity_matches_the_worked_example():
    # |(0, 0, -1) + a (0, 0, -2)| = 1 + 2a, which equals 5 at a = 2.
    dynamic = np.zeros((N_SAMPLES, 3))
    dynamic[10] = [0.0, 0.0, -2.0]
    assert scale_for_peak(np.array([0.0, 0.0, -1.0]), dynamic, 5.0) == pytest.approx(2.0, abs=1e-12)


def test_scale_without_gravity_is_the_target_over_the_largest_sample():
    dynamic = np.zeros((N_SAMPLES, 3))
    dynamic[3] = [0.0, 3.0, 4.0]
    dynamic[7] = [1.0, 0.0, 0.0]
    assert scale_for_peak(np.zeros(3), dynamic, 10.0) == pytest.approx(2.0, abs=1e-12)


def test_scaled_template_reaches_the_target_peak_exactly():
    rng = np.random.default_rng(1)
    dynamic = rng.normal(0, 1, (N_SAMPLES, 3))
    rest = np.array([0.1, -0.2, -0.95])
    for target in (2.2, 7.3, 28.0):
        a = scale_for_peak(rest, dynamic, target)
        assert np.linalg.norm(rest + a * dynamic, axis=1).max() == pytest.approx(target, abs=1e-9)


def test_scale_refuses_a_target_inside_the_resting_size():
    dynamic = np.ones((N_SAMPLES, 3))
    with pytest.raises(ValueError):
        scale_for_peak(np.array([0.0, 0.0, -1.0]), dynamic, 0.9)


def test_without_gravity_or_rounding_every_feature_is_unchanged_by_scaling():
    rng = np.random.default_rng(2)
    template = rng.normal(0, 0.4, (N_SAMPLES, 3)) + GRAVITY
    template[9] += [3.0, 1.0, 9.0]
    peaks = np.linspace(2.5, 25.0, 12)
    synthetic = null_shape_set(template, GRAVITY, peaks, 200.0, keep_gravity=False, quantise=False)
    features = all_features(synthetic)
    for feature in FEATURE_COLUMNS:
        assert np.isnan(spearman_or_nan(features[feature], peaks)), feature


def test_rounding_puts_every_sample_on_the_amplitude_step():
    rng = np.random.default_rng(3)
    template = rng.normal(0, 0.4, (N_SAMPLES, 3)) + GRAVITY
    synthetic = null_shape_set(template, GRAVITY, [3.0, 9.0], 200.0, keep_gravity=True, quantise=True)
    steps = stack_axes(synthetic) / QUANTISATION_STEP_G
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)


def test_with_gravity_crest_factor_tracks_the_peak_of_a_single_spike():
    # One spike on a 1 g floor: crest factor = v / sqrt((39 + v^2) / 40) rises with v, so rho must be +1.
    template = resting_event_with_spike(rest=[0.0, 0.0, -1.0], spike_at=(10,), spike=(0.0, 0.0, -3.0))
    peaks = np.linspace(2.5, 25.0, 10)
    synthetic = null_shape_set(template, np.array([0.0, 0.0, -1.0]), peaks, 200.0,
                               keep_gravity=True, quantise=False)
    features = all_features(synthetic)
    assert spearman_or_nan(features["crest_factor"], magnitude(synthetic).max(axis=1)) == pytest.approx(1.0)
    np.testing.assert_allclose(magnitude(synthetic).max(axis=1), peaks, atol=1e-9)


def test_rounding_noise_counts_as_constant():
    assert np.isnan(spearman_or_nan(3.0 + 1e-15 * np.arange(10), np.arange(10)))
    assert spearman_or_nan(np.arange(10.0), np.arange(10)) == pytest.approx(1.0)


def test_null_shape_correlations_have_one_row_per_template_variant_and_feature():
    rng = np.random.default_rng(4)
    xyz = rng.normal(0, 0.3, (2, N_SAMPLES, 3)) + GRAVITY
    xyz[:, 9] += [0.0, 2.0, 6.0]
    events = make_events(xyz)
    table = null_shape_correlations(events, resting_vector(events), [2.5, 5.0, 10.0, 20.0])
    assert len(table) == 2 * len(NULL_SHAPE_VARIANTS) * len(FEATURE_COLUMNS)
    exact = table[table["variant"] == "gravity_removed_exact"]
    assert exact["rho"].isna().all()


@pytest.mark.parametrize("share, reading", [
    (0.5, "reproduced by scaling"), (0.9, "reproduced by scaling"),
    (0.1, "exceeds scaling"), (0.0, "exceeds scaling"), (0.3, "partly reproduced")])
def test_the_reading_rule_boundaries(share, reading):
    assert null_shape_reading(share) == reading


def test_the_summary_counts_in_the_direction_of_the_real_association():
    table = pd.DataFrame({
        "template": [0, 1, 2, 3],
        "variant": ["gravity_kept_quantised"] * 4,
        "feature": ["frac_above_half_peak"] * 4,
        "rho": [-0.9, -0.5, 0.2, np.nan],
    })
    row = summarise_null_shape(table, {"frac_above_half_peak": -0.6}, {"frac_above_half_peak": 0.0}).iloc[0]
    assert row["share_at_least_as_strong"] == 0.25
    assert row["n_constant"] == 1
    assert row["reading"] == "partly reproduced"
    assert row["compared_with"] == "raw features"


def test_variants_without_gravity_are_compared_with_the_gravity_removed_features():
    table = pd.DataFrame({"template": [0, 1], "variant": ["gravity_removed_quantised"] * 2,
                          "feature": ["crest_factor"] * 2, "rho": [0.5, 0.7]})
    row = summarise_null_shape(table, {"crest_factor": 0.9}, {"crest_factor": 0.6}).iloc[0]
    assert row["rho_real"] == 0.6 and row["share_at_least_as_strong"] == 0.5


def test_features_off_the_stage_four_shortlist_are_not_read():
    table = pd.DataFrame({"template": [0, 1], "variant": ["gravity_kept_quantised"] * 2,
                          "feature": ["z_neg_share"] * 2, "rho": [0.9, 0.9]})
    row = summarise_null_shape(table, {"z_neg_share": -0.1}, {"z_neg_share": -0.1}).iloc[0]
    assert row["reading"].startswith("not read")


def test_a_template_that_cannot_reach_the_smallest_peak_is_marked_unusable():
    event = np.tile([0.0, 0.0, -2.7], (N_SAMPLES, 1))
    event[20] = [0.0, 0.0, -9.0]
    events = make_events([event])
    table = null_shape_correlations(events, np.array([[0.0, 0.0, -2.7]]), [2.3, 5.0, 9.0])
    kept = table[table["variant"] == "gravity_kept_quantised"]
    assert (~kept["usable"]).all() and kept["rho"].isna().all()
    removed = table[table["variant"] == "gravity_removed_quantised"]
    assert removed["usable"].all()
    summary = summarise_null_shape(table, dict.fromkeys(FEATURE_COLUMNS, 0.5), dict.fromkeys(FEATURE_COLUMNS, 0.5))
    screened = summary[(summary["variant"] == "gravity_kept_quantised") & summary["feature"].isin(SCREENED_FEATURES)]
    assert (screened["reading"] == "no usable template").all() and len(screened) == 6


def test_diagnostics_count_gravity_like_estimates_and_flipped_z():
    rest = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -0.2]])
    summary = resting_diagnostics(rest, ["d1", "d2", "d3"], reference=[0.0, 0.0, -1.0])
    assert (summary["n_gravity_like"], summary["n_below_half_g"], summary["n_z_positive"]) == (2, 1, 1)
    assert "quiet_residual_g" not in summary
    assert summary["median_angle_to_reference_deg"] == pytest.approx(0.0, abs=1e-6)


def test_within_date_angles_are_zero_for_a_steady_orientation_and_skip_single_events():
    rest = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -0.8], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    angles = within_date_angles(rest, ["a", "a", "b", "c"])
    np.testing.assert_allclose(angles, [0.0, 0.0], atol=1e-6)


def test_within_date_angles_measure_a_turned_logger():
    rest = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(within_date_angles(rest, ["a", "a"]), [45.0, 45.0], atol=1e-6)


def free_fall_then_rest_event():
    """Eight free-fall samples at 0.19 g, an impact, then rest at (0, 0, -0.96) g: first samples are not gravity."""
    event = np.tile([0.0, 0.0, -0.96], (N_SAMPLES, 1))
    event[:8] = [0.0, 0.0, -0.19]
    event[8:12] = [[0.0, 0.0, -3.0], [0.4, 0.0, -9.0], [0.0, 0.0, -4.0], [0.0, 0.0, -2.0]]
    return event


def test_the_quiet_median_finds_gravity_after_free_fall_where_the_first_samples_do_not():
    events = make_events([free_fall_then_rest_event()])
    np.testing.assert_allclose(resting_vector(events, "quiet_median"), [[0.0, 0.0, -0.96]], atol=1e-12)
    np.testing.assert_allclose(resting_vector(events, "first_median", n_first=5), [[0.0, 0.0, -0.19]], atol=1e-12)


def test_the_primary_estimator_is_the_quiet_median():
    assert PRIMARY_REST_METHOD == "quiet_median"


def test_the_quiet_median_falls_back_to_the_window_median_and_says_so():
    event = np.tile([0.0, 0.0, -0.19], (N_SAMPLES, 1))
    event[20] = [0.0, 0.0, -1.0]
    event[21] = [0.0, 0.0, -5.0]
    events = make_events([event])
    estimate = resting_estimate(events, "quiet_median")
    assert estimate.fallback.tolist() == [True]
    np.testing.assert_allclose(estimate.rest, np.median(stack_axes(events), axis=1), atol=1e-12)


def test_the_band_lead_median_uses_only_the_samples_before_the_band_is_first_left():
    event = np.tile([0.0, 0.0, -1.0], (N_SAMPLES, 1))
    event[:4] = [0.0, 0.1, -1.0]
    event[4] = [0.0, 0.0, -6.0]
    events = make_events([event])
    estimate = resting_estimate(events, "band_lead_median")
    assert (estimate.n_used.tolist(), estimate.fallback.tolist()) == ([4], [False])
    np.testing.assert_allclose(estimate.rest, [[0.0, 0.1, -1.0]], atol=1e-12)


def test_an_event_that_starts_outside_the_band_falls_back_for_the_band_lead_median():
    event = np.tile([0.0, 0.0, -1.0], (N_SAMPLES, 1))
    event[0] = [0.0, 0.0, -2.9]
    estimate = resting_estimate(make_events([event]), "band_lead_median")
    assert estimate.fallback.tolist() == [True]


def test_the_before_peak_median_erases_a_peak_at_the_first_sample():
    # The documented failure: with the peak at sample 0 the estimate is that sample, so the peak vanishes.
    event = np.tile([0.0, 0.0, -1.0], (N_SAMPLES, 1))
    event[0] = [1.0, -1.2, -2.5]
    events = make_events([event])
    removed = remove_gravity(events, resting_vector(events, "before_peak_median"))
    assert magnitude(removed)[0, 0] == 0.0


@pytest.mark.parametrize("sensor", SENSORS, ids=lambda s: s.name)
def test_the_primary_estimator_never_needs_its_fallback_on_the_real_waveforms(sensor):
    assert not resting_estimate(load_waveforms(sensor), PRIMARY_REST_METHOD).fallback.any()


@pytest.mark.parametrize("sensor", SENSORS, ids=lambda s: s.name)
def test_every_logged_axis_maximum_is_a_multiple_of_the_amplitude_step(sensor):
    shocks = read_sheet(sensor, "shocks", header=0)
    for axis in ("X", "Y", "Z"):
        steps = shocks[f"Maximum: {axis}-axis (g)"].to_numpy(dtype=float) / QUANTISATION_STEP_G
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)


@pytest.mark.parametrize("sensor, expected", [
    (TOP, (0.020, -0.076, -1.035)), (BOTTOM, (0.079, 0.129, -1.007))], ids=["top", "bottom"])
def test_the_inclination_sheet_holds_one_initial_position(sensor, expected):
    sheet = read_inclination(sensor)
    assert len(sheet) == 1
    np.testing.assert_allclose(sheet[["x_g", "y_g", "z_g"]].to_numpy()[0], expected, atol=1e-12)
    assert sheet["note"].iloc[0] == "Initial position"
    assert str(sheet["time"].iloc[0].date()) == "2026-03-12"


def test_the_gravity_removed_design_lines_up_with_the_committed_tables(tmp_path):
    # A copy of the committed table stands in for the gravity-removed one, so the rows must match load_design exactly.
    path = tmp_path / "copy.csv"
    pd.read_csv("outputs/features/features_75x12.csv").to_csv(path, index=False)
    for dataset in ("bottom", "top", "pooled"):
        design = load_gravity_removed_design(dataset, "full", path=path)
        committed = load_design(dataset, "full")
        pd.testing.assert_frame_equal(design.X, committed.X)
        assert np.array_equal(design.y, committed.y)
        assert np.array_equal(design.groups, committed.groups)
        assert design.feature_set == "full_gravity_removed"
    assert "crest_factor" not in load_gravity_removed_design("bottom", "strict", path=path).X.columns
    assert load_gravity_removed_design("bottom", "nopeak", path=path).X.shape[1] == 8


def test_the_gravity_removed_design_refuses_rows_out_of_order(tmp_path):
    path = tmp_path / "shuffled.csv"
    pd.read_csv("outputs/features/features_75x12.csv").iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_gravity_removed_design("bottom", "full", path=path)


def test_the_gravity_removed_design_refuses_missing_values(tmp_path):
    path = tmp_path / "missing.csv"
    table = pd.read_csv("outputs/features/features_75x12.csv")
    table.loc[3, "spectral_entropy"] = np.nan
    table.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_gravity_removed_design("bottom", "full", path=path)
