"""Controls for why crest_factor tracks severity: gravity, pure scaling and the recording chain.

Written 29 September 2026, after the critical evaluation of 28 September, and
reviewed and corrected on the same day before any of it was used for a
project result. Every feature in Stages 2 to 6 was computed on the magnitude
of the raw three-axis signal, and that signal contains gravity: at rest the
magnitude sits near 1 g. A floor of about 1 g under a peak that ranges from 2
to 28 g makes a ratio such as peak / RMS grow with the peak even if the form
of the shock never changes. This module holds the two controls that test
that mechanism instead of interpreting it.

The first is a null-shape control. It takes one real event, splits it into its
resting vector and its dynamic part (the signal minus the resting vector), and
scales the dynamic part so that the peak matches each of the sensor's logged
peaks in turn. Within one synthetic set the form of the shock is identical and
only its size changes, so any correlation between a feature and the peak comes
from the recording chain rather than from the shocks: from the resting vector
added back, from the amplitude step, or from both. Each variant switches one of
those two on or off. Without the resting vector and without rounding, all twelve
features are exactly unchanged by scaling (they differ by about 1e-15, which is
floating-point noise), so no correlation can appear at all; a feature that comes
out constant is recorded as constant rather than given a correlation computed
from rounding noise.

The second recomputes all twelve features after subtracting each event's
resting vector, so that the Stage 5 models can be rerun on waveforms without the
gravity floor. Three columns change meaning when that happens: the energy shares
become shares of the dynamic energy only, and z_neg_share becomes the share of
samples below the event's resting Z level. The column names are kept so that
the Stage 5 code can use the table unchanged.

Both controls need the resting vector, which is gravity as the sensor sees it.
It has to be estimated from each event's own samples, for two reasons found in
the data. The logger's orientation changes: Bottom rests with Z pointing down on
most events up to 18 May, with Z up on most events from 19 May to 19 June and
with Y down on 20 to 22 June, with exceptions on several dates, and Top rests
with Z up on most events of 20 and 22 April and Z down otherwise, so no single
vector serves every event. And the samples
before the trigger are often not at rest: in many Bottom events the first eight
or so samples have a magnitude of 0.2 to 0.5 g, which is what a logger in (near)
free fall just before an impact reads, so "the first few samples" often measure
the fall rather than gravity.

The primary estimator, "quiet_median", is the median of each axis over the
samples whose magnitude lies within the resting band of 0.75 to 1.25 g, wherever
they fall in the window, because at rest an accelerometer reads 1 g and samples
near 0 g (free fall) or far above 1 g (the shock) cannot be at rest. It needs at
least three such samples and otherwise falls back to the window median; on this
data the fallback is never used (at least four quiet samples on Bottom, six on
Top). The alternatives kept for the sensitivity check are "band_lead_median",
the median over the samples before the magnitude first leaves the resting band
(the natural reading of "the samples before the trigger", which needs a fallback
because many events start outside the band), "window_median", the median of each
axis over all 40 samples, "first_median", the median over the first n_first
samples, and "before_peak_median", the median over the samples before the peak.
The choice between them uses no label and no model result; see
resting_diagnostics and outputs/notes/stage7_decisions.md.

The Bottom event whose peak is its first sample (30 June 2026) is a sustained
swing with no resting segment. No constant-vector estimator gets it right: the
quiet and window medians come out near 0.3 to 0.4 g in size, the first-sample
median near 2.7 g, the band-lead estimator has no samples before the band is
left and falls back to the window median, and the before-peak estimator uses the
peak sample itself, which erases the peak from the gravity-removed signal.

The Inclination sheet cannot replace this estimate. In both exports it holds a
single row, the logger's initial position on 12 March 2026, before the export
window starts, and the data show that the orientation changed afterwards.
read_inclination returns that row so that the job can print it.

The amplitude step is 0.192 g rather than the 0.19 g in
outputs/notes/data_state.md: every axis maximum in the Shocks sheet is an exact
multiple of 0.192 g, and the Shock Details values are those multiples rounded to
two decimals. The largest readings, +24.58 g and -24.38 g, are 128 and -127
steps, and nothing lies beyond them, which looks like the end of the measuring
range, so the largest shocks are probably clipped.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from shockshape.datasets import FEATURE_COLUMNS, load_design, load_tables
from shockshape.features import time_domain_features
from shockshape.io_excel import read_sheet
from shockshape.parse import magnitude
from shockshape.spectral import spectral_features

QUANTISATION_STEP_G = 0.192
REST_METHODS = ("quiet_median", "band_lead_median", "window_median", "first_median", "before_peak_median")
PRIMARY_REST_METHOD = "quiet_median"
RESTING_BAND_G = (0.75, 1.25)
MIN_REST_SAMPLES = 3

GRAVITY_FEATURES_PATH = Path("outputs/features/features_75x12_gravity_removed.csv")
GRAVITY_FEATURE_SETS = ("full", "strict", "nopeak")
PEAKEDNESS_FEATURES = ["crest_factor", "frac_above_half_peak", "skew_mag", "kurtosis_mag"]

INCLINATION_HEADER = ["Measurement time (UTC+2)", "X-axis (mg)", "Y-axis (mg)", "Z-axis (mg)",
                      "Inclination (°)", "Initial position"]

NULL_SHAPE_VARIANTS = {
    "gravity_kept_quantised": (True, True),
    "gravity_kept_exact": (True, False),
    "gravity_removed_quantised": (False, True),
    "gravity_removed_exact": (False, False),
}
CONSTANT_TOLERANCE = 1e-9
REPRODUCED_AT = 0.5
EXCEEDS_AT = 0.1
SCREENED_FEATURES = ["crest_factor", "frac_above_half_peak", "skew_mag", "kurtosis_mag",
                     "spectral_entropy", "spectral_centroid"]


def stack_axes(events):
    """Return the x, y and z samples of every event as one array of shape (n_events, n_samples, 3), in g.

    Convention: the last axis is ordered x, y, z, the order parse_sensor stores them in.
    """
    return np.stack([np.asarray(events[axis], dtype=float) for axis in ("x", "y", "z")], axis=-1)


class RestEstimate(NamedTuple):
    """Resting vectors with a record of how each was obtained, one entry per event."""

    rest: np.ndarray
    n_used: np.ndarray
    fallback: np.ndarray


def resting_estimate(events, method=PRIMARY_REST_METHOD, n_first=5, band=RESTING_BAND_G,
                     min_samples=MIN_REST_SAMPLES):
    """Estimate each event's resting vector and return it with the number of samples used and a fallback flag.

    Convention: "quiet_median" is the per-axis median over the samples whose magnitude lies inside `band`, wherever
    they are; "band_lead_median" the per-axis median over the samples before the magnitude first leaves `band`; both
    fall back to "window_median", the per-axis median over all samples, when fewer than `min_samples` samples qualify,
    and flag it. "first_median" is the median over the first n_first samples and "before_peak_median" the median over
    the samples before the first magnitude peak, or the first sample alone when the peak is the first sample, which
    then gives a wrong estimate. Only the event's own samples are used, so no estimate carries information from one
    event to another, and no label is used.
    """
    xyz = stack_axes(events)
    n_events, n_samples, _ = xyz.shape
    mag = np.linalg.norm(xyz, axis=-1)
    low, high = band
    in_band = (mag >= low) & (mag <= high)
    window = np.median(xyz, axis=1)
    fallback = np.zeros(n_events, dtype=bool)

    if method == "window_median":
        return RestEstimate(window, np.full(n_events, n_samples), fallback)
    if method == "first_median":
        if not 1 <= n_first <= n_samples:
            raise ValueError(f"n_first must be between 1 and {n_samples}, got {n_first}")
        return RestEstimate(np.median(xyz[:, :n_first, :], axis=1), np.full(n_events, n_first), fallback)
    if method == "before_peak_median":
        peak = np.argmax(mag, axis=1)
        used = np.maximum(peak, 1)
        rest = np.stack([np.median(xyz[i, :used[i], :], axis=0) for i in range(n_events)])
        return RestEstimate(rest, used, fallback)
    if method in ("quiet_median", "band_lead_median"):
        rest = window.copy()
        used = np.zeros(n_events, dtype=int)
        for i in range(n_events):
            if method == "quiet_median":
                chosen = in_band[i]
            else:
                lead = n_samples if in_band[i].all() else int(np.argmin(in_band[i]))
                chosen = np.arange(n_samples) < lead
            used[i] = int(chosen.sum())
            if used[i] >= min_samples:
                rest[i] = np.median(xyz[i, chosen, :], axis=0)
            else:
                fallback[i] = True
                used[i] = n_samples
        return RestEstimate(rest, used, fallback)
    raise ValueError(f"method must be one of {REST_METHODS}, got {method!r}")


def resting_vector(events, method=PRIMARY_REST_METHOD, n_first=5):
    """Estimate each event's resting vector, gravity in the sensor frame, as an (n_events, 3) array in g.

    Convention: see resting_estimate, which this wraps; the band and the minimum sample count are the module defaults.
    """
    return resting_estimate(events, method, n_first).rest


def remove_gravity(events, rest):
    """Return a copy of `events` with each event's resting vector subtracted from its x, y and z samples.

    Convention: `rest` has one row per event, as resting_vector returns it; every other key of `events`, such as fs
    and t, is copied unchanged, so the result can go straight into the Stage 2 and Stage 3 feature functions.
    """
    xyz = stack_axes(events)
    rest = np.asarray(rest, dtype=float)
    if rest.shape != (xyz.shape[0], 3):
        raise ValueError(f"rest must have shape ({xyz.shape[0]}, 3), got {rest.shape}")
    dynamic = xyz - rest[:, None, :]
    result = dict(events)
    result["x"], result["y"], result["z"] = dynamic[..., 0], dynamic[..., 1], dynamic[..., 2]
    return result


def all_features(events):
    """Return the twelve Stage 2 and Stage 3 features of every event, in the column order Stage 5 uses.

    Convention: the features come from the project's own time_domain_features and spectral_features, at their
    committed conventions (rectangular window, power spectrum), so a difference from the committed table can only come
    from the input signal.
    """
    table = pd.concat([time_domain_features(events), spectral_features(events)], axis=1)
    return table[FEATURE_COLUMNS]


def gravity_removed_features(events, method=PRIMARY_REST_METHOD, n_first=5):
    """Return (features, rest): the twelve features after subtracting each event's resting vector, and those vectors.

    Convention: the resting vector is estimated by resting_vector with the same method and n_first; the energy shares
    and z_neg_share keep their names but describe the dynamic part only (see the module docstring).
    """
    rest = resting_vector(events, method, n_first)
    return all_features(remove_gravity(events, rest)), rest


def within_date_angles(rest, dates):
    """Return, for every event on a date with at least two events, the angle in degrees to that date's mean direction.

    Convention: each resting vector is turned into a unit vector, the unit vectors of one date are averaged and the
    average is normalised; a logger that kept its orientation through a day gives small angles. Events alone on their
    date are left out. This uses no label.
    """
    rest = np.asarray(rest, dtype=float)
    dates = np.asarray(dates)
    unit = rest / np.maximum(np.linalg.norm(rest, axis=1, keepdims=True), 1e-12)
    angles = []
    for date in np.unique(dates):
        members = dates == date
        if members.sum() < 2:
            continue
        mean = unit[members].mean(axis=0)
        mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
        angles.extend(np.degrees(np.arccos(np.clip(unit[members] @ mean, -1.0, 1.0))))
    return np.asarray(angles, dtype=float)


def resting_diagnostics(rest, dates, reference=None, gravity_like=RESTING_BAND_G):
    """Summarise a set of resting-vector estimates with checks that use no label; returns a dict.

    Convention: an estimate is "gravity-like" if its size lies inside `gravity_like`, 0.75 to 1.25 g by default, which
    leaves room for the 0.192 g step and small tilts; for quiet_median this check is partly circular, because that
    estimator selects samples of about that size, although the median of those samples can still fall outside it.
    median_within_date_angle_deg is the median of within_date_angles, which is not circular for any estimator. The
    angle to `reference` (the Inclination sheet's initial position), if given, is in degrees. The draft's "quiet
    residual", the median distance of all samples from the estimate, is not reported: it rewards whichever estimate is
    most central among all samples, shock and free fall included, which the window median is by construction.
    """
    rest = np.asarray(rest, dtype=float)
    size = np.linalg.norm(rest, axis=1)
    low, high = gravity_like
    angles = within_date_angles(rest, dates)
    summary = {
        "n_events": int(len(rest)),
        "median_size_g": float(np.median(size)),
        "n_gravity_like": int(np.sum((size >= low) & (size <= high))),
        "n_below_half_g": int(np.sum(size < 0.5)),
        "n_z_positive": int(np.sum(rest[:, 2] > 0)),
        "median_within_date_angle_deg": float(np.median(angles)) if angles.size else np.nan,
    }
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        cosine = rest @ reference / (np.maximum(size, 1e-12) * np.linalg.norm(reference))
        summary["median_angle_to_reference_deg"] = float(np.degrees(np.median(np.arccos(np.clip(cosine, -1, 1)))))
    return summary


def read_inclination(sensor):
    """Return the Inclination sheet as a DataFrame of time, x_g, y_g, z_g, inclination_deg and note, one row per reading.

    Convention: the sheet is read by position, like every other sheet, and its header row is checked against the
    English names this export uses so that a changed export fails loudly. The axes are converted from mg to g.
    """
    sheet = read_sheet(sensor, "inclination")
    header = [str(value).strip() for value in sheet.iloc[0]]
    if header != INCLINATION_HEADER:
        raise ValueError(f"{sensor.name}: unexpected Inclination header {header}")
    rows = sheet.iloc[1:].reset_index(drop=True)
    return pd.DataFrame({
        "time": pd.to_datetime(rows.iloc[:, 0]),
        "x_g": pd.to_numeric(rows.iloc[:, 1]).to_numpy(dtype=float) / 1000.0,
        "y_g": pd.to_numeric(rows.iloc[:, 2]).to_numpy(dtype=float) / 1000.0,
        "z_g": pd.to_numeric(rows.iloc[:, 3]).to_numpy(dtype=float) / 1000.0,
        "inclination_deg": pd.to_numeric(rows.iloc[:, 4]).to_numpy(dtype=float),
        "note": rows.iloc[:, 5].astype(str).to_numpy(),
    })


def scale_for_peak(rest, dynamic, target_peak):
    """Return the factor a >= 0 at which the largest sample size |rest + a * d_k| equals target_peak.

    Convention: `rest` is one (3,) vector, which is zero when gravity is left out, and `dynamic` one (n_samples, 3)
    array. Each sample's size starts below the target at a = 0 and, its square being a convex quadratic in a, crosses
    it exactly once for a > 0, at the positive root of |d_k|^2 a^2 + 2 (rest . d_k) a + |rest|^2 - target^2 = 0. The
    first sample to reach the target sets the peak, so the answer is the smallest of those roots. With rest = 0 it
    reduces to target / max_k |d_k|.
    """
    rest = np.asarray(rest, dtype=float)
    dynamic = np.asarray(dynamic, dtype=float)
    rest_squared = float(rest @ rest)
    if target_peak ** 2 <= rest_squared:
        raise ValueError(f"target peak {target_peak} g does not exceed the resting size {np.sqrt(rest_squared):.3f} g")
    size_squared = np.sum(dynamic ** 2, axis=1)
    moving = size_squared > 0
    if not moving.any():
        raise ValueError("the dynamic part is zero at every sample, so it cannot be scaled to a peak")
    a, b = size_squared[moving], dynamic[moving] @ rest
    c = rest_squared - target_peak ** 2
    roots = (-b + np.sqrt(b ** 2 - a * c)) / a
    return float(roots.min())


def null_shape_set(template_xyz, rest, target_peaks, fs, keep_gravity=True, quantise=True,
                   step=QUANTISATION_STEP_G):
    """Return a synthetic events dict holding one scaled copy of a single template's dynamic part per target peak.

    Convention: the dynamic part is template minus rest; each copy is rest (or zero when keep_gravity is False) plus
    the dynamic part times the factor from scale_for_peak; quantise rounds every axis to the nearest multiple of
    `step`, the logger's amplitude step, after scaling. The copies share the template's form exactly.
    """
    template_xyz = np.asarray(template_xyz, dtype=float)
    rest = np.asarray(rest, dtype=float)
    dynamic = template_xyz - rest
    base = rest if keep_gravity else np.zeros(3)
    scales = np.array([scale_for_peak(base, dynamic, peak) for peak in target_peaks])
    waves = base + scales[:, None, None] * dynamic[None, :, :]
    if quantise:
        waves = np.round(waves / step) * step
    return {"x": waves[..., 0], "y": waves[..., 1], "z": waves[..., 2], "fs": float(fs)}


def spearman_or_nan(values, other):
    """Return the Spearman correlation of two sequences, or NaN if `values` is constant.

    Convention: a feature counts as constant when its range is at most CONSTANT_TOLERANCE times its largest size (or
    CONSTANT_TOLERANCE itself below 1), so that differences created only by floating-point rounding are not ranked.
    """
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return np.nan
    if np.ptp(values) <= CONSTANT_TOLERANCE * max(1.0, float(np.abs(values).max())):
        return np.nan
    return float(spearmanr(values, other).statistic)


def null_shape_correlations(events, rest, target_peaks, variants=None, step=QUANTISATION_STEP_G):
    """Return one row per template, variant and feature: the Spearman rho between that feature and the synthetic peak.

    Convention: every event of `events` serves as a template in turn, with its own row of `rest`; `target_peaks` are
    the sensor's logged peaks; the correlation is against each synthetic event's realised peak magnitude after
    rounding, which is what the logger would report as the vector sum. Constant features get NaN. A template whose
    resting vector is at least as large as the smallest target peak cannot be scaled down to it, so all its rows get
    NaN and usable = False; that happens only when the resting estimate is not gravity, for example when the first
    samples are already part of a shock.
    """
    variants = NULL_SHAPE_VARIANTS if variants is None else variants
    xyz = stack_axes(events)
    rest = np.asarray(rest, dtype=float)
    rows = []
    for template in range(xyz.shape[0]):
        for variant, (keep_gravity, quantise) in variants.items():
            try:
                synthetic = null_shape_set(xyz[template], rest[template], target_peaks, events["fs"],
                                           keep_gravity, quantise, step)
            except ValueError:
                rows.extend({"template": template, "variant": variant, "feature": feature, "usable": False,
                             "rho": np.nan} for feature in FEATURE_COLUMNS)
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                features = all_features(synthetic)
            peak = magnitude(synthetic).max(axis=1)
            for feature in FEATURE_COLUMNS:
                rows.append({
                    "template": template,
                    "variant": variant,
                    "feature": feature,
                    "usable": True,
                    "rho": spearman_or_nan(features[feature], peak),
                })
    return pd.DataFrame(rows)


def null_shape_reading(share, reproduced_at=REPRODUCED_AT, exceeds_at=EXCEEDS_AT):
    """Return the pre-registered reading of one feature's null-shape result from the share of templates that reach it.

    Convention: "reproduced by scaling" if at least `reproduced_at` of the templates give a correlation at least as
    strong as the real one in the same direction, "exceeds scaling" if at most `exceeds_at` do, and "partly
    reproduced" in between. The thresholds are fixed in outputs/notes/stage7_decisions.md before the run.
    """
    if share >= reproduced_at:
        return "reproduced by scaling"
    if share <= exceeds_at:
        return "exceeds scaling"
    return "partly reproduced"


def summarise_null_shape(correlations, real_rho_with_gravity, real_rho_without_gravity, variants=None):
    """Return one row per variant and feature: quartiles of rho across templates, the real rho and the reading.

    Convention: each synthetic variant is compared with the real feature computed the same way, so variants that keep
    the resting vector are compared with the committed raw features and variants that remove it with the real
    gravity-removed features (same resting estimate). share_at_least_as_strong is taken over usable templates and
    counts those whose rho is at least the real rho when the real one is positive, or at most it when negative; a
    constant feature (NaN) never counts, because it cannot produce any association. The reading is given only for
    SCREENED_FEATURES, the six features that survived the Stage 4 correction on both sensors; for the other six the
    real association is too weak for "reproduced" or "exceeds" to mean anything, and they are listed as not read.
    """
    variants = NULL_SHAPE_VARIANTS if variants is None else variants
    if "usable" not in correlations.columns:
        correlations = correlations.assign(usable=True)
    rows = []
    for (variant, feature), group in correlations.groupby(["variant", "feature"], sort=False):
        keep_gravity, _ = variants[variant]
        real = float((real_rho_with_gravity if keep_gravity else real_rho_without_gravity)[feature])
        usable = group["usable"].to_numpy(dtype=bool)
        rho = group["rho"].to_numpy(dtype=float)[usable]
        finite = rho[np.isfinite(rho)]
        reach = np.isfinite(rho) & ((rho >= real) if real >= 0 else (rho <= real))
        share = float(np.mean(reach)) if rho.size else np.nan
        if feature not in SCREENED_FEATURES:
            reading = "not read (not on the Stage 4 shortlist)"
        elif not rho.size:
            reading = "no usable template"
        else:
            reading = null_shape_reading(share)
        rows.append({
            "variant": variant,
            "feature": feature,
            "compared_with": "raw features" if keep_gravity else "gravity-removed features",
            "n_templates": int(len(group)),
            "n_unusable": int(np.sum(~usable)),
            "n_constant": int(np.sum(~np.isfinite(rho))),
            "rho_median": float(np.median(finite)) if finite.size else np.nan,
            "rho_q25": float(np.percentile(finite, 25)) if finite.size else np.nan,
            "rho_q75": float(np.percentile(finite, 75)) if finite.size else np.nan,
            "rho_real": real,
            "share_at_least_as_strong": share,
            "reading": reading,
        })
    return pd.DataFrame(rows)


def load_gravity_removed_design(dataset="bottom", feature_set="full", path=GRAVITY_FEATURES_PATH,
                                features_path=None, labels_path=None):
    """Return a Stage 5 Design whose features are the gravity-removed ones, with the same labels and date groups.

    Convention: the gravity-removed table must have the same columns and the same sensor order as
    features_75x12.csv, which is checked, so its rows line up with labels_75.csv. "strict" drops crest_factor and
    "nopeak" drops the same four peakedness features as the Stage 6 no-peakedness run, named in advance rather than
    re-selected by their correlation on the new features. feature_set in the result is "<set>_gravity_removed".
    """
    if feature_set not in GRAVITY_FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {GRAVITY_FEATURE_SETS}, got {feature_set!r}")
    table_kwargs = {}
    if features_path is not None:
        table_kwargs["features_path"] = features_path
    if labels_path is not None:
        table_kwargs["labels_path"] = labels_path
    committed, _ = load_tables(**table_kwargs)
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python run_stage8.py gravity first, from the project root.")
    removed = pd.read_csv(path)
    if list(removed.columns) != list(committed.columns):
        raise ValueError(f"{path} columns differ from the committed feature table")
    if not removed["sensor"].equals(committed["sensor"]):
        raise ValueError(f"{path} rows are not in the committed sensor order")
    if not np.isfinite(removed[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains missing or infinite values")
    base = load_design(dataset, "full", **table_kwargs)
    mask = np.ones(len(removed), dtype=bool) if dataset == "pooled" else (removed["sensor"] == dataset).to_numpy()
    X = removed.loc[mask, FEATURE_COLUMNS].reset_index(drop=True)
    if feature_set == "strict":
        X = X.drop(columns=["crest_factor"])
    elif feature_set == "nopeak":
        X = X.drop(columns=PEAKEDNESS_FEATURES)
    return base._replace(X=X, feature_set=f"{feature_set}_gravity_removed")
