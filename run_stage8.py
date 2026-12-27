"""Stage 8: the analyses added after the critical evaluation of 28 September 2026.

Written 29 September 2026 and reviewed the same day. The roadmap has seven
stages. This script holds the analyses that the critical evaluation
recommended. Each of them, together with the rule for reading its result, is
fixed in the section "Pre-registration of the post-critique analyses" of
outputs/notes/stage7_decisions.md, which is committed before this script is
first run for a result. The evaluation reported one unregistered run of most
of them, and an exploratory run of the reviewed code was made on 29 September
2026 (results/job1_methodological_fixes/ in the handoff repository), both of
which I have read, so what the note fixes in advance is the project's own
version of each analysis and how it will be read, not ignorance of the outcome.
The script does one job per run, chosen on the command line:

    python run_stage8.py gravity       resting vectors, their checks, gravity-removed features, sensitivity table
    python run_stage8.py nullshape     the null-shape control on both sensors, for every per-event estimator
    python run_stage8.py gravitysvm    permutation tests, SVM on gravity-removed features
    python run_stage8.py gravityrf     permutation tests, forest on gravity-removed features (slow)
    python run_stage8.py benchmark     best-single-feature rule with its permutation test, threshold-free summaries
    python run_stage8.py sensorsvm     pooled SVM with labels shuffled only within sensor, and the sensor-only baseline
    python run_stage8.py sensorrf      the same for the forest (slow)
    python run_stage8.py foldlabels    the median cut recomputed inside every leave-one-out fold
    python run_stage8.py errors        false_low and false_high for every configuration the report quotes
    python run_stage8.py table         the Stage 6 and Stage 8 p-values as one family, with both corrections

The gravity job must run first, because it writes
outputs/features/features_75x12_gravity_removed.csv, which gravitysvm,
gravityrf and benchmark read, and the table job must run last. Everything else
runs in any order. The gravity and nullshape jobs read the waveforms in
outputs/waveforms/, so run_stage1.py must have been run, and the gravity job
also reads the Inclination sheet of each raw export in data/. The errors job
reads outputs/results/stage5_runs.csv and stops unless it holds seeds 0 to 4,
because `python run_stage5.py --seeds 0` rewrites that file with one seed.

Every permutation test uses leave-one-out, seed 0 and 999 shuffles, the same
method as every Stage 6 figure. --shuffles changes the number, for a quick trial
that the job works (for example --shuffles 19); the number used is written into
every results row, so a trial run cannot be mistaken for the reported one.
--only runs one configuration of a permutation job (for example --only
bottom/full), and its row replaces the row for the same configuration in the
results file, so a job can be completed in parts. --jobs sets the number of
processor cores (default all). Each permutation job checks that the
permutation score equals the accuracy of the leave-one-out predictions it
reports, as Stage 6 does, and stops if they disagree. Only the column called
seconds records timing, so reproduce.py can leave it out of its comparison.

The reading rules, fixed in outputs/notes/stage7_decisions.md before any run:

The Stage 8 permutation p-values join the eighteen of Stage 6 in one family of
32, with Bonferroni as the primary correction, as in Stage 6. A gravity-removed
configuration counts as evidence that the features predict the label once the
gravity floor is gone if its Bonferroni-corrected p-value is at most 0.05 and the
lower bound of its interval is above the dataset's floor. The best-single-feature
rule is read the same way. A pooled configuration uses more than sensor identity
if its within-sensor Bonferroni-corrected p-value is at most 0.05 and the lower
bound of its interval is above the sensor-only accuracy from the same job. The
table job applies these three rules and writes the outcome into
meets_reading_rule. A null-shape feature is "reproduced by scaling" when at least
half the templates give a correlation with the peak at least as strong as the
real one, and "exceeds scaling" when at most a tenth do. The gravity-removed
Bottom result counts as robust to the resting-vector estimate if, under every
alternative per-event estimator in the sensitivity table, the SVM and the forest
both keep the lower bound of their interval above 0.500. The fixed label is
judged not to have inflated a configuration if no held-out label changes when
the cut is recomputed on the training rows and, with class-balanced weights,
the fold-median accuracy is at most one event below the fixed-label accuracy of
the same model; the unweighted comparison is reported too, but it favours the
fold-median labels by construction (see shockshape.exposures), so it is not
what the rule reads. Every result is reported whichever way it falls.

Run the script from the project root.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from shockshape.benchmarks import (
    add_recalls,
    best_single_feature_rule,
    check_stage5_seeds,
    error_type_table,
    error_types,
    out_of_fold,
    rule_permutation_test,
    threshold_free_summary,
)
from shockshape.config import SENSORS
from shockshape.controls import (
    GRAVITY_FEATURES_PATH,
    PEAKEDNESS_FEATURES,
    PRIMARY_REST_METHOD,
    RESTING_BAND_G,
    SCREENED_FEATURES,
    all_features,
    load_gravity_removed_design,
    null_shape_correlations,
    read_inclination,
    remove_gravity,
    resting_diagnostics,
    resting_estimate,
    summarise_null_shape,
)
from shockshape.datasets import FEATURE_COLUMNS, load_design, load_tables
from shockshape.exposures import (
    evaluate_with_fold_median_labels,
    label_quantity,
    sensor_only_predictions,
    within_sensor_permutation_test,
)
from shockshape.features import load_waveforms
from shockshape.labels import event_dates, median_split
from shockshape.models import evaluate
from shockshape.parse import magnitude
from shockshape.screen import benjamini_hochberg, bonferroni
from shockshape.validation import clopper_pearson, permutation_test

SCHEME = "loocv"
RANDOM_STATE = 0
N_PERMUTATIONS = 999
P_THRESHOLD = 0.05
ALIGNMENT_TOLERANCE_G = 0.01

RESULTS_DIR = Path("outputs/results")

REST_VARIANTS = [("quiet_median", 5), ("band_lead_median", 5), ("window_median", 5), ("first_median", 3),
                 ("first_median", 5), ("first_median", 8), ("before_peak_median", 5)]
GRAVITY_CONFIGURATIONS = [("bottom", "full"), ("bottom", "strict"), ("bottom", "nopeak"), ("top", "full")]
BENCHMARK_DATASETS = ["bottom", "top"]
SENSOR_FEATURE_SETS = ["full", "strict"]
FOLD_LABEL_DATASETS = ["bottom", "top", "pooled"]
FOLD_LABEL_TOLERANCE_EVENTS = 1

STAGE6_TABLE = RESULTS_DIR / "stage6_results_table.csv"
STAGE8_SOURCES = [
    "stage8_permutation_gravity_svm.csv",
    "stage8_permutation_gravity_rf.csv",
    "stage8_benchmark_tests.csv",
    "stage8_permutation_withinsensor_svm.csv",
    "stage8_permutation_withinsensor_rf.csv",
]
STAGE8_FAMILY_SIZE = 14
TABLE_COLUMNS = ["shuffle", "dataset", "feature_set", "model", "n_correct", "n_samples", "accuracy", "ci_low",
                 "ci_high", "n_permutations", "n_at_least_as_good", "p_value"]
ROW_KEY = ["shuffle", "dataset", "feature_set", "model"]


def rest_name(method, n_first):
    return f"first{n_first}_median" if method == "first_median" else method


def check_alignment(sensor, events, labels):
    """Return this sensor's logged vector sums after checking that they belong to these waveforms, event by event."""
    rows = labels[labels["sensor"] == sensor.name]
    dates = pd.Series(event_dates(events)).astype(str).to_numpy()
    if not np.array_equal(dates, rows["date"].to_numpy(dtype=str)):
        raise ValueError(f"{sensor.name}: label dates do not match the waveform timestamps row for row")
    peaks = rows["vecsum_g"].to_numpy(dtype=float)
    deviation = np.abs(magnitude(events).max(axis=1) - peaks)
    if deviation.max() > ALIGNMENT_TOLERANCE_G:
        raise ValueError(f"{sensor.name}: peak magnitude and logged vector sum differ by up to {deviation.max():.4f} g")
    return peaks


def interval_columns(n_correct, n_samples):
    low, high = clopper_pearson(int(n_correct), int(n_samples))
    return {"n_correct": int(n_correct), "n_samples": int(n_samples), "accuracy": n_correct / n_samples,
            "ci_low": low, "ci_high": high}


def permutation_columns(score, permutation_scores, p_value):
    permutation_scores = np.asarray(permutation_scores, dtype=float)
    return {
        "n_permutations": int(len(permutation_scores)),
        "n_at_least_as_good": int(np.sum(permutation_scores >= score)),
        "p_value": float(p_value),
        "shuffled_mean": float(np.mean(permutation_scores)),
        "shuffled_max": float(np.max(permutation_scores)),
    }


def write_rows(path, rows, order):
    """Write result rows to path, replacing any earlier row for the same configuration and keeping the others.

    Convention: a configuration is identified by ROW_KEY; rows are sorted into `order`, a list of (dataset,
    feature_set, model) triples, so the file comes out the same however the job was split into parts.
    """
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        replaced = old.set_index(ROW_KEY).index.isin(new.set_index(ROW_KEY).index)
        new = pd.concat([old[~replaced], new], ignore_index=True)
    rank = {key: i for i, key in enumerate(order)}
    new = new.assign(_rank=[rank.get((d, f, m), len(rank)) for d, f, m in
                            zip(new["dataset"], new["feature_set"], new["model"])])
    new.sort_values("_rank", kind="stable").drop(columns="_rank").to_csv(path, index=False)


def write_scores(path, configuration, permutation_scores):
    """Write one configuration's shuffled scores in long form (configuration, permutation, score), replacing old ones."""
    new = pd.DataFrame({"configuration": configuration,
                        "permutation": np.arange(1, len(permutation_scores) + 1),
                        "score": np.asarray(permutation_scores, dtype=float)})
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["configuration"] != configuration], new], ignore_index=True)
    new.to_csv(path, index=False)


def permutation_row(design, model, n_permutations, n_jobs, shuffle="free", sensors=None):
    """Evaluate one configuration, run its permutation test and return (row, shuffled scores), as Stage 6 does."""
    result = evaluate(design, model, SCHEME, RANDOM_STATE)
    n_correct = int(np.sum(result.y_true == result.y_pred))
    start = time.perf_counter()
    if shuffle == "free":
        perm = permutation_test(design, model, SCHEME, n_permutations, RANDOM_STATE, n_jobs=n_jobs)
    elif shuffle == "within_sensors":
        perm = within_sensor_permutation_test(design, sensors, model, n_permutations, RANDOM_STATE, n_jobs=n_jobs)
    else:
        raise ValueError(f"unknown shuffle {shuffle!r}")
    seconds = time.perf_counter() - start
    if not np.isclose(perm.score, n_correct / design.n_samples, rtol=0, atol=1e-12):
        raise RuntimeError(f"{design.dataset}/{design.feature_set}/{model}: permutation score {perm.score} does not "
                           f"match the leave-one-out accuracy {n_correct}/{design.n_samples}")
    row = {"shuffle": shuffle, "dataset": design.dataset, "feature_set": design.feature_set, "model": model,
           "scheme": SCHEME, "random_state": RANDOM_STATE, **interval_columns(n_correct, design.n_samples),
           **error_types(result.y_true, result.y_pred),
           **permutation_columns(perm.score, perm.permutation_scores, perm.p_value),
           "floor": design.no_information_rate, "seconds": seconds}
    return row, perm.permutation_scores


def print_row(row):
    print(f"{row['shuffle']:<15}{row['dataset']:<7}{row['feature_set']:<24}{row['model']:<20}"
          f"{row['n_correct']:>3}/{row['n_samples']:<3}= {row['accuracy']:.3f}  "
          f"CI {row['ci_low']:.3f} to {row['ci_high']:.3f}  "
          f"p {row['p_value']:.4f} ({row['n_at_least_as_good']} of {row['n_permutations']})  "
          f"{row.get('seconds', 0.0):.1f} s", flush=True)


def run_gravity():
    _, labels = load_tables()
    vectors, diagnostics, sensitivity, removed = [], [], [], []
    for sensor in SENSORS:
        events = load_waveforms(sensor)
        peaks = check_alignment(sensor, events, labels)
        dates = pd.Series(event_dates(events)).astype(str).to_numpy()

        inclination = read_inclination(sensor)
        if len(inclination) != 1:
            raise RuntimeError(f"{sensor.name}: expected one Inclination row, found {len(inclination)}")
        reference = inclination[["x_g", "y_g", "z_g"]].to_numpy(dtype=float)[0]
        print(f"{sensor.name}: Inclination sheet holds {len(inclination)} row, {inclination['note'].iloc[0]!r} at "
              f"{inclination['time'].iloc[0]}: ({reference[0]:+.3f}, {reference[1]:+.3f}, {reference[2]:+.3f}) g, "
              f"size {np.linalg.norm(reference):.3f} g, inclination {inclination['inclination_deg'].iloc[0]:.0f} deg",
              flush=True)

        estimates = {rest_name(method, n): resting_estimate(events, method, n) for method, n in REST_VARIANTS}
        n_events = len(dates)
        for name, estimate in estimates.items():
            summary = {"sensor": sensor.name, "method": name, "primary": name == PRIMARY_REST_METHOD,
                       "n_fallback": int(estimate.fallback.sum()),
                       **resting_diagnostics(estimate.rest, dates, reference)}
            diagnostics.append(summary)
            print(f"    {name:<20} gravity-like {summary['n_gravity_like']:>2}/{summary['n_events']}  "
                  f"below 0.5 g {summary['n_below_half_g']:>2}  Z positive {summary['n_z_positive']:>2}  "
                  f"within-date angle {summary['median_within_date_angle_deg']:5.1f} deg  "
                  f"fallback {summary['n_fallback']:>2}", flush=True)
            for event in range(n_events):
                vector = estimate.rest[event]
                vectors.append({"sensor": sensor.name, "event": event, "date": dates[event], "method": name,
                                "x_g": vector[0], "y_g": vector[1], "z_g": vector[2],
                                "size_g": float(np.linalg.norm(vector)),
                                "n_samples_used": int(estimate.n_used[event]),
                                "fallback_to_window_median": bool(estimate.fallback[event])})
        inclination_rest = np.tile(reference, (n_events, 1))
        diagnostics.append({"sensor": sensor.name, "method": "inclination", "primary": False, "n_fallback": 0,
                            **resting_diagnostics(inclination_rest, dates, reference)})

        primary = estimates[PRIMARY_REST_METHOD].rest
        removed.append(all_features(remove_gravity(events, primary)).assign(sensor=sensor.name)[["sensor", *FEATURE_COLUMNS]])

        base = load_design(sensor.name, "full")
        candidates = {name: estimate.rest for name, estimate in estimates.items()}
        candidates["inclination"] = inclination_rest
        for name, rest in candidates.items():
            X = all_features(remove_gravity(events, rest))
            design = base._replace(X=X[FEATURE_COLUMNS], feature_set=f"full_gravity_removed_{name}")
            rho = float(spearmanr(X["crest_factor"], peaks).statistic)
            for model in ("svm", "rf"):
                result = evaluate(design, model, SCHEME, RANDOM_STATE)
                n_correct = int(np.sum(result.y_true == result.y_pred))
                sensitivity.append({"sensor": sensor.name, "method": name, "primary": name == PRIMARY_REST_METHOD,
                                    "model": model, "rho_crest_factor_peak": rho,
                                    **interval_columns(n_correct, design.n_samples),
                                    "above_floor": bool(clopper_pearson(n_correct, design.n_samples)[0]
                                                        > design.no_information_rate)})
                print(f"    sensitivity {name:<20} {model:<4} {n_correct}/{design.n_samples}  "
                      f"rho(crest_factor, peak) {rho:+.3f}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(removed, ignore_index=True).to_csv(GRAVITY_FEATURES_PATH, index=False)
    pd.DataFrame(vectors).to_csv(RESULTS_DIR / "stage8_resting_vectors.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(RESULTS_DIR / "stage8_resting_diagnostics.csv", index=False)
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(RESULTS_DIR / "stage8_gravity_sensitivity.csv", index=False)
    bottom = sensitivity[(sensitivity["sensor"] == "bottom") & (sensitivity["method"] != "inclination")]
    robust = bool(bottom["above_floor"].all())
    print(f"robustness rule (Bottom, every per-event estimator, both models above the floor): "
          f"{'met' if robust else 'NOT met'}")
    print(f"saved {GRAVITY_FEATURES_PATH} and three stage8 results files")


def run_nullshape():
    _, labels = load_tables()
    per_template, summaries = [], []
    for sensor in SENSORS:
        events = load_waveforms(sensor)
        peaks = check_alignment(sensor, events, labels)
        committed = load_design(sensor.name, "full").X
        rho_raw = {f: float(spearmanr(committed[f], peaks).statistic) for f in FEATURE_COLUMNS}
        for method, n_first in REST_VARIANTS:
            name = rest_name(method, n_first)
            start = time.perf_counter()
            rest = resting_estimate(events, method, n_first).rest
            removed = all_features(remove_gravity(events, rest))
            rho_removed = {f: float(spearmanr(removed[f], peaks).statistic) for f in FEATURE_COLUMNS}
            table = null_shape_correlations(events, rest, peaks)
            summary = summarise_null_shape(table, rho_raw, rho_removed)
            for frame in (table, summary):
                frame.insert(0, "rest_method", name)
                frame.insert(0, "sensor", sensor.name)
            per_template.append(table)
            summaries.append(summary)
            print(f"{sensor.name} ({name}, {time.perf_counter() - start:.1f} s)", flush=True)
            for row in summary.itertuples():
                if (row.variant in ("gravity_kept_quantised", "gravity_removed_quantised")
                        and row.feature in SCREENED_FEATURES):
                    print(f"    {row.variant:<26}{row.feature:<22} rho median {row.rho_median:+.3f} "
                          f"(IQR {row.rho_q25:+.3f} to {row.rho_q75:+.3f}), real {row.rho_real:+.3f}, "
                          f"unusable {row.n_unusable}, constant {row.n_constant:>2}, "
                          f"share {row.share_at_least_as_strong:.2f}: {row.reading}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(per_template, ignore_index=True).to_csv(RESULTS_DIR / "stage8_nullshape_rho.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(RESULTS_DIR / "stage8_nullshape_summary.csv", index=False)
    print("saved stage8_nullshape_rho.csv and stage8_nullshape_summary.csv")


def selected(configurations, only):
    """Return the configurations named by --only ("dataset/feature_set"), or all of them."""
    if only is None:
        return configurations
    chosen = [c for c in configurations if "/".join(c) == only]
    if not chosen:
        raise SystemExit(f"--only {only} is not one of {['/'.join(c) for c in configurations]}")
    return chosen


def run_gravity_permutations(model, n_permutations, n_jobs, only):
    summary_path = RESULTS_DIR / f"stage8_permutation_gravity_{model}.csv"
    scores_path = RESULTS_DIR / f"stage8_permutation_scores_gravity_{model}.csv"
    order = [(d, f"{s}_gravity_removed", model) for d, s in GRAVITY_CONFIGURATIONS]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for dataset, feature_set in selected(GRAVITY_CONFIGURATIONS, only):
        design = load_gravity_removed_design(dataset, feature_set)
        row, permutation_scores = permutation_row(design, model, n_permutations, n_jobs)
        write_rows(summary_path, [row], order)
        write_scores(scores_path, f"{dataset}_{feature_set}", permutation_scores)
        print_row(row)


def run_benchmark(n_permutations):
    _, labels = load_tables()
    tests, summaries, per_event = [], [], []
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scores_path = RESULTS_DIR / "stage8_permutation_scores_benchmark.csv"
    for dataset in BENCHMARK_DATASETS:
        design = load_design(dataset, "full")
        peaks, _ = label_quantity(dataset, labels)
        y = design.y
        columns = list(design.X.columns)

        start = time.perf_counter()
        rule = best_single_feature_rule(design.X, y)
        perm = rule_permutation_test(design.X, y, n_permutations, RANDOM_STATE)
        seconds = time.perf_counter() - start
        n_correct = int(np.sum(rule.y_pred == y))
        if not np.isclose(perm.score, n_correct / len(y), rtol=0, atol=1e-12):
            raise RuntimeError(f"{dataset}: rule permutation score does not match its predictions")
        chosen = pd.Series([columns[j] for j in rule.chosen]).value_counts()
        tests.append({"shuffle": "free", "dataset": dataset, "feature_set": "full", "model": "single_feature_rule",
                      "scheme": SCHEME, "random_state": RANDOM_STATE, **interval_columns(n_correct, len(y)),
                      **error_types(y, rule.y_pred),
                      **permutation_columns(perm.score, perm.permutation_scores, perm.p_value),
                      "floor": design.no_information_rate,
                      "features_chosen": "; ".join(f"{name}: {count}" for name, count in chosen.items()),
                      "seconds": seconds})
        write_scores(scores_path, f"{dataset}_single_feature_rule", perm.permutation_scores)
        print_row(tests[-1])
        print(f"    feature chosen per fold: {tests[-1]['features_chosen']}", flush=True)

        svm = out_of_fold(design.X, y, "svm")
        forest = out_of_fold(design.X, y, "rf", RANDOM_STATE)
        for name, model_result in (("svm", svm), ("rf", forest)):
            stage5 = evaluate(design, name, SCHEME, RANDOM_STATE)
            if not np.array_equal(model_result.y_pred, stage5.y_pred):
                raise RuntimeError(f"{dataset}/{name}: out-of-fold predictions differ from evaluate")
        candidates = {"svm_full": (svm.scores, svm.y_pred), "rf_full": (forest.scores, forest.y_pred),
                      "single_feature_rule": (rule.scores, rule.y_pred),
                      "crest_factor_alone_post_hoc": (design.X["crest_factor"].to_numpy(dtype=float), None)}
        for name, (event_scores, predictions) in candidates.items():
            auc, rho = threshold_free_summary(event_scores, y, peaks)
            row = {"dataset": dataset, "method": name, "auc": auc, "rho_score_peak": rho}
            if predictions is not None:
                row.update(interval_columns(int(np.sum(predictions == y)), len(y)))
            summaries.append(row)
            print(f"    {dataset:<7}{name:<28} AUC {auc:.3f}  rho(score, peak) {rho:+.3f}", flush=True)

        for event in range(len(y)):
            per_event.append({"dataset": dataset, "event": event, "y": int(y[event]), "vecsum_g": peaks[event],
                              "score_svm": svm.scores[event], "score_rf": forest.scores[event],
                              "score_rule": rule.scores[event], "rule_feature": columns[rule.chosen[event]]})

        if GRAVITY_FEATURES_PATH.exists():
            removed = load_gravity_removed_design(dataset, "full")
            rule_removed = best_single_feature_rule(removed.X, y)
            chosen_removed = pd.Series([columns[j] for j in rule_removed.chosen]).value_counts()
            n_correct = int(np.sum(rule_removed.y_pred == y))
            summaries.append({"dataset": dataset, "method": "single_feature_rule_gravity_removed",
                              **dict(zip(("auc", "rho_score_peak"),
                                         threshold_free_summary(rule_removed.scores, y, peaks))),
                              **interval_columns(n_correct, len(y)),
                              "features_chosen": "; ".join(f"{k}: {v}" for k, v in chosen_removed.items())})
            print(f"    {dataset:<7}rule on gravity-removed features {n_correct}/{len(y)}, chosen "
                  f"{summaries[-1]['features_chosen']} (descriptive, no p-value)", flush=True)

        pd.DataFrame(tests).to_csv(RESULTS_DIR / "stage8_benchmark_tests.csv", index=False)
        pd.DataFrame(summaries).to_csv(RESULTS_DIR / "stage8_benchmark_threshold_free.csv", index=False)
        pd.DataFrame(per_event).to_csv(RESULTS_DIR / "stage8_benchmark_scores.csv", index=False)


def run_sensor_permutations(model, n_permutations, n_jobs, only):
    _, labels = load_tables()
    _, sensors = label_quantity("pooled", labels)
    summary_path = RESULTS_DIR / f"stage8_permutation_withinsensor_{model}.csv"
    scores_path = RESULTS_DIR / f"stage8_permutation_scores_withinsensor_{model}.csv"
    order = [("pooled", f, model) for f in SENSOR_FEATURE_SETS]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for (_, feature_set) in selected([("pooled", f) for f in SENSOR_FEATURE_SETS], only):
        design = load_design("pooled", feature_set)
        baseline = sensor_only_predictions(sensors, design.y)
        baseline_correct = int(np.sum(baseline == design.y))
        row, permutation_scores = permutation_row(design, model, n_permutations, n_jobs, "within_sensors", sensors)
        row["sensor_only_correct"] = baseline_correct
        row["sensor_only_accuracy"] = baseline_correct / design.n_samples
        write_rows(summary_path, [row], order)
        write_scores(scores_path, f"pooled_{feature_set}", permutation_scores)
        print_row(row)
        print(f"    sensor identity alone: {baseline_correct}/{design.n_samples}", flush=True)


FOLD_LABEL_VARIANTS = [("svm", None), ("rf", None), ("dummy", None), ("svm", "balanced"), ("rf", "balanced")]


def run_foldlabels():
    _, labels = load_tables()
    rows = []
    for dataset in FOLD_LABEL_DATASETS:
        values, _ = label_quantity(dataset, labels)
        for feature_set in ("full", "strict"):
            design = load_design(dataset, feature_set)
            if not np.array_equal(median_split(values)[0], design.y):
                raise RuntimeError(f"{dataset}: the whole-data median split does not reproduce the Stage 4 labels")
            for model, class_weight in FOLD_LABEL_VARIANTS:
                start = time.perf_counter()
                fold = evaluate_with_fold_median_labels(design.X, values, model, RANDOM_STATE, class_weight)
                if model in ("svm", "rf") and class_weight is None:
                    stage5 = evaluate(design, model, SCHEME, RANDOM_STATE)
                    if not np.array_equal(fold.y_pred_fixed, stage5.y_pred):
                        raise RuntimeError(f"{dataset}/{feature_set}/{model}: fixed-label predictions differ from "
                                           f"Stage 5")
                n = len(values)
                low, high = clopper_pearson(fold.n_correct, n)
                weighting = class_weight or "none"
                rule = None
                if class_weight == "balanced":
                    rule = bool(fold.n_held_out_changed == 0
                                and fold.n_correct >= fold.n_correct_fixed - FOLD_LABEL_TOLERANCE_EVENTS)
                rows.append({"dataset": dataset, "feature_set": feature_set, "model": model,
                             "class_weight": weighting, "n_samples": n,
                             "n_correct_fixed": fold.n_correct_fixed, "n_correct_fold": fold.n_correct,
                             "accuracy_fixed": fold.n_correct_fixed / n, "accuracy_fold": fold.n_correct / n,
                             "ci_low_fold": low, "ci_high_fold": high,
                             "held_out_labels_changed": fold.n_held_out_changed,
                             "max_training_labels_changed": int(fold.n_train_changed.max()),
                             "mean_training_labels_changed": float(fold.n_train_changed.mean()),
                             "meets_reading_rule": rule,
                             "seconds": time.perf_counter() - start})
                r = rows[-1]
                print(f"{dataset:<7}{feature_set:<7}{model:<6}{weighting:<9} fixed {r['n_correct_fixed']}/{n}, "
                      f"fold-median {fold.n_correct}/{n} (CI {low:.3f} to {high:.3f}); held-out labels changed "
                      f"{r['held_out_labels_changed']}, training labels changed per fold at most "
                      f"{r['max_training_labels_changed']}"
                      + ("" if rule is None else f"; rule {'met' if rule else 'NOT met'}"), flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "stage8_fold_median_labels.csv", index=False)


def run_errors():
    runs = pd.read_csv(RESULTS_DIR / "stage5_runs.csv")
    check_stage5_seeds(runs)
    table = error_type_table(runs)
    table.insert(0, "source", "stage5_runs.csv")

    loocv = runs[(runs["scheme"] == SCHEME) & runs["model"].isin(["svm", "rf"])]
    spread = loocv.groupby(["dataset", "feature_set", "model"], sort=False)["false_low"].agg(["min", "max"])
    table["false_low_min_seeds_0_4"] = [spread.loc[(r.dataset, r.feature_set, r.model), "min"] for r in table.itertuples()]
    table["false_low_max_seeds_0_4"] = [spread.loc[(r.dataset, r.feature_set, r.model), "max"] for r in table.itertuples()]

    nopeak_committed = pd.read_csv(RESULTS_DIR / "stage6_permutation_nopeak.csv")
    full = load_design("bottom", "full")
    nopeak = full._replace(X=full.X.drop(columns=PEAKEDNESS_FEATURES), feature_set="nopeak")
    extra = []
    for model in ("svm", "rf"):
        result = evaluate(nopeak, model, SCHEME, RANDOM_STATE)
        counts = error_types(result.y_true, result.y_pred)
        committed = int(nopeak_committed.loc[nopeak_committed["model"] == model, "n_correct"].iloc[0])
        if counts["true_low"] + counts["true_high"] != committed:
            raise RuntimeError(f"no-peakedness {model}: recomputed accuracy differs from the Stage 6 file")
        extra.append({"source": "recomputed", "dataset": "bottom", "feature_set": "nopeak", "model": model,
                      "n_samples": nopeak.n_samples, **counts})
    table = pd.concat([table, add_recalls(pd.DataFrame(extra))], ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "stage8_error_types.csv", index=False)
    for r in table.itertuples():
        print(f"{r.dataset:<7}{r.feature_set:<7}{r.model:<4} false_low {r.false_low:>2}  false_high {r.false_high:>2}"
              f"  recall high {r.recall_high:.2f} ({r.recall_high_ci_low:.2f} to {r.recall_high_ci_high:.2f})"
              f"  recall low {r.recall_low:.2f}", flush=True)


def reading_rule(row):
    """Apply the pre-registered reading rule to one Stage 8 row of the combined table; None for Stage 6 rows."""
    if row["stage"] != 8:
        return None
    passes_p = row["p_bonferroni"] <= P_THRESHOLD
    if row["shuffle"] == "within_sensors":
        return bool(passes_p and row["ci_low"] > row["sensor_only_accuracy"])
    return bool(passes_p and row["ci_low"] > row["floor"])


def build_results_table():
    stage6 = pd.read_csv(STAGE6_TABLE)
    stage6.insert(0, "stage", 6)
    frames = [stage6[["stage", *TABLE_COLUMNS]]]
    stage8_rows = 0
    for source in STAGE8_SOURCES:
        frame = pd.read_csv(RESULTS_DIR / source)
        frame.insert(0, "stage", 8)
        if "sensor_only_accuracy" not in frame.columns:
            frame["sensor_only_accuracy"] = np.nan
        frames.append(frame[["stage", *TABLE_COLUMNS, "floor", "sensor_only_accuracy"]])
        stage8_rows += len(frame)
    if stage8_rows != STAGE8_FAMILY_SIZE:
        raise RuntimeError(f"expected {STAGE8_FAMILY_SIZE} Stage 8 p-values, found {stage8_rows}")
    table = pd.concat(frames, ignore_index=True)
    for row in table.itertuples():
        low, high = clopper_pearson(int(row.n_correct), int(row.n_samples))
        if not (np.isclose(low, row.ci_low, rtol=0, atol=1e-9) and np.isclose(high, row.ci_high, rtol=0, atol=1e-9)):
            raise RuntimeError(f"interval for row {row.Index} does not match its count")
    p_values = table["p_value"].to_numpy()
    table["p_at_floor"] = np.isclose(p_values, 1 / (table["n_permutations"].to_numpy() + 1), rtol=0, atol=1e-12)
    table["p_bonferroni"] = bonferroni(p_values)
    table["p_benjamini_hochberg"] = benjamini_hochberg(p_values)
    table["meets_reading_rule"] = [reading_rule(row) for _, row in table.iterrows()]
    return table


def run_table():
    table = build_results_table()
    table.to_csv(RESULTS_DIR / "stage8_results_table.csv", index=False)
    print(f"{len(table)} p-values in one family")
    fewer = table[table["n_permutations"] < N_PERMUTATIONS]
    if len(fewer):
        print(f"WARNING: {len(fewer)} p-values come from fewer than {N_PERMUTATIONS} shuffles; their corrected values "
              f"are limited by resolution and are not read against the rule")
    for row in table.itertuples():
        bound = "<=" if row.p_at_floor else "= "
        rule = "" if row.meets_reading_rule is None or pd.isna(row.meets_reading_rule) else \
            ("  rule met" if row.meets_reading_rule else "  rule NOT met")
        print(f"stage {row.stage} {row.shuffle:<15}{row.dataset:<7}{row.feature_set:<24}{row.model:<20}"
              f"{row.n_correct:>3}/{row.n_samples:<3}= {row.accuracy:.3f}  p {bound}{row.p_value:.3f} "
              f"({row.n_permutations})  Bonferroni {bound}{row.p_bonferroni:.3f}  "
              f"BH {bound}{row.p_benjamini_hochberg:.4f}{rule}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", choices=["gravity", "nullshape", "gravitysvm", "gravityrf", "benchmark",
                                        "sensorsvm", "sensorrf", "foldlabels", "errors", "table"])
    parser.add_argument("--shuffles", type=int, default=N_PERMUTATIONS,
                        help="shuffles per permutation test; every reported result uses 999")
    parser.add_argument("--only", default=None,
                        help="run one configuration of a permutation job, for example bottom/full or pooled/strict")
    parser.add_argument("--jobs", type=int, default=-1, help="processor cores for the shuffles (default: all)")
    args = parser.parse_args()
    if args.shuffles < 1:
        parser.error("--shuffles must be at least 1")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.job == "gravity":
        run_gravity()
    elif args.job == "nullshape":
        run_nullshape()
    elif args.job == "gravitysvm":
        run_gravity_permutations("svm", args.shuffles, args.jobs, args.only)
    elif args.job == "gravityrf":
        run_gravity_permutations("rf", args.shuffles, args.jobs, args.only)
    elif args.job == "benchmark":
        run_benchmark(args.shuffles)
    elif args.job == "sensorsvm":
        run_sensor_permutations("svm", args.shuffles, args.jobs, args.only)
    elif args.job == "sensorrf":
        run_sensor_permutations("rf", args.shuffles, args.jobs, args.only)
    elif args.job == "foldlabels":
        run_foldlabels()
    elif args.job == "errors":
        run_errors()
    elif args.job == "table":
        run_table()


if __name__ == "__main__":
    main()
