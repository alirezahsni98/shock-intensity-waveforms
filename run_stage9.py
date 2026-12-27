"""Stage 9: clustering the peaks, beside the median-split results of Stages 4 to 8.

Written 10 November 2026. This stage looks for natural groups in the shocks by
unsupervised learning and then trains the algorithms again on those groups.
Every analysis below, and the rule for reading it, is fixed in
outputs/notes/stage9_decisions.md, which is committed before this script is
first run for a result. The script does one job per run,
chosen on the command line, in this order:

    python run_stage9.py describe      histogram, skewness, range, ties and range-end events of each logger's log peaks
    python run_stage9.py simulate      the registered simulation of the decision rule (slow: run on the server)
    python run_stage9.py decide        the dip test and the skew-normal bootstrap test on each logger, BIC and ICL
    python run_stage9.py sensitivity   the bootstrap test again with the exponential null
    python run_stage9.py stability     bootstrap Jaccard of the two groups, only for a logger that passed the rule
    python run_stage9.py compare       median-split labels against cluster labels
    python run_stage9.py retrainsvm    the Stage 5 SVM on in-fold cluster labels, with its permutation test
    python run_stage9.py retrainrf     the same for the forest (slow: run on the server)
    python run_stage9.py table         the four retraining p-values with Bonferroni over four and the reading rule

The stability job reads outputs/results/stage9_decision.csv, so decide must run
first, and table must run after both retraining jobs. The describe and decide
jobs read the waveforms in outputs/waveforms/, so run_stage1.py must have been
run; nothing reads the raw exports in data/.

--shuffles sets the number of bootstrap samples (simulate, decide,
sensitivity) or shuffles (retrainsvm, retrainrf); every reported result uses
999, and anything less is only a trial that a job works (for example
--shuffles 19). --replicates sets the replicates per simulation cell; the
registered number is 200. Both numbers are written into every results row, so
a trial run cannot be mistaken for the reported one. --only runs one logger of
a retraining job (for example --only bottom), and its row replaces the row for
the same configuration in the results file. --jobs sets the number of processor
cores (default all). Only columns called seconds record timing.

Seeds. Every random number comes from NumPy's default generator seeded with a
list whose first entry names the analysis (1 decide, 2 sensitivity, 3
stability, 4 simulate) and whose second is the logger (0 Bottom, 1 Top) or, in
the simulation, the cell. The retraining uses seed 0 for the models and the
shuffles, as in Stages 6 and 8.

The histogram bins are 0.1 wide on the natural-log scale, starting at log(2 g),
the trigger. They are for description only.

The reading rules, fixed in outputs/notes/stage9_decisions.md before any run:
a logger's peaks form natural groups only if the dip test and the skew-normal
bootstrap test both give p <= 0.05; a failed skew-normal fit means no groups. If
a logger passes and more than half of its high group are events with an axis
sample at the end of the recorded range, the group is read as possibly made by
the measuring range. A retraining configuration counts as predicting the
cluster label if its p-value, Bonferroni-corrected over the four retraining
tests, is at most 0.05 and the lower bound of its interval is above the floor,
the share of the larger class among the labels the held-out events received in
their own folds. Every result is reported whichever way it falls.

Run the script from the project root.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from run_stage8 import check_alignment, interval_columns, permutation_columns, write_rows, write_scores  # noqa: E402
from shockshape.clustering import (  # noqa: E402
    ALPHA,
    LOGGERS,
    N_BOOTSTRAP,
    N_REPLICATES,
    N_RESAMPLES,
    TRIGGER_G,
    bootstrap_lr_test,
    cluster_labels,
    cluster_permutation_test,
    comparison_table,
    decision_rule,
    describe_log_peaks,
    evaluate_with_fold_cluster_labels,
    information_criteria,
    log_peaks,
    range_end_events,
    recall_columns,
    run_simulation,
    simulation_cells,
    stability,
)
from shockshape.config import SENSORS  # noqa: E402
from shockshape.datasets import load_design, load_tables  # noqa: E402
from shockshape.features import load_waveforms  # noqa: E402
from shockshape.screen import bonferroni  # noqa: E402
from shockshape.validation import clopper_pearson  # noqa: E402

RANDOM_STATE = 0
SEED_DECIDE, SEED_SENSITIVITY, SEED_STABILITY, SEED_SIMULATION = 1, 2, 3, 4
N_PERMUTATIONS = 999
HISTOGRAM_WIDTH = 0.1
RETRAIN_FAMILY_SIZE = 4

RESULTS_DIR = Path("outputs/results")
FIGURES_DIR = Path("outputs/figures")
RETRAIN_PATH = RESULTS_DIR / "stage9_retraining.csv"
RETRAIN_ORDER = [(logger, "full", model) for logger in LOGGERS for model in ("svm", "rf")]


def logger_index(logger):
    return LOGGERS.index(logger)


def range_end_flags(logger, labels):
    """Return one logger's range-end flags after checking that its waveforms belong to its labels, event by event."""
    sensor = next(s for s in SENSORS if s.name == logger)
    events = load_waveforms(sensor)
    check_alignment(sensor, events, labels)
    return range_end_events(events)


def run_describe():
    _, labels = load_tables()
    rows, bins = [], []
    fig, axes = plt.subplots(1, len(LOGGERS), figsize=(10, 3.5), constrained_layout=True)
    for ax, logger in zip(axes, LOGGERS):
        values = log_peaks(logger, labels)
        flags = range_end_flags(logger, labels)
        row = {"logger": logger, **describe_log_peaks(values), "n_range_end_events": int(flags.sum())}
        rows.append(row)
        edges = np.log(TRIGGER_G) + HISTOGRAM_WIDTH * np.arange(
            int(np.ceil((values.max() - np.log(TRIGGER_G)) / HISTOGRAM_WIDTH)) + 2)
        counts, _ = np.histogram(values, bins=edges)
        bins += [{"logger": logger, "bin_low": lo, "bin_high": hi, "n_events": int(n)}
                 for lo, hi, n in zip(edges[:-1], edges[1:], counts)]
        ax.hist(values, bins=edges, color="0.4", edgecolor="white")
        ax.set_title(f"{logger.capitalize()} ({len(values)} events)")
        ax.set_xlabel("log of the logged peak (log g)")
        ax.set_ylabel("events")
        print(f"{logger:<7} n {row['n']}  peaks {row['min_g']:.2f} to {row['max_g']:.2f} g  "
              f"skewness of log {row['skewness_log']:+.3f}  distinct {row['distinct_values']}  "
              f"tied events {row['tied_events']}  range-end events {row['n_range_end_events']}", flush=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "stage9_log_peaks.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "stage9_descriptives.csv", index=False)
    pd.DataFrame(bins).to_csv(RESULTS_DIR / "stage9_histogram.csv", index=False)
    print("saved stage9_descriptives.csv, stage9_histogram.csv and outputs/figures/stage9_log_peaks.png")


def run_simulate(n_bootstrap, n_replicates, n_jobs):
    _, labels = load_tables()
    cells = simulation_cells({logger: log_peaks(logger, labels) for logger in LOGGERS})
    for cell in cells:
        if not cell["fit_ok"]:
            raise RuntimeError(f"{cell['logger']}: the skew-normal fit to the real log peaks failed, so the "
                               "single-group cell has no null; see the pre-registration")
    start = time.perf_counter()
    replicates, summary = run_simulation(cells, n_replicates, n_bootstrap, SEED_SIMULATION, n_jobs)
    seconds = time.perf_counter() - start
    summary = summary.merge(pd.DataFrame(cells).drop(columns=["logger", "n", "case", "separation"]), on="cell")
    summary["seconds"] = seconds
    replicates.to_csv(RESULTS_DIR / "stage9_simulation_replicates.csv", index=False)
    summary.to_csv(RESULTS_DIR / "stage9_simulation.csv", index=False)
    for row in summary.itertuples():
        print(f"{row.logger:<7} n {row.n:<3} {row.case:<7} groups {row.n_groups:>3}/{row.n_replicates} "
              f"({row.ci_low:.3f} to {row.ci_high:.3f})  dip alone {row.n_dip_rejects:>3}  "
              f"bootstrap alone {row.n_lr_rejects:>3}  failed fits {row.n_fit_failed}", flush=True)
    print(f"{n_replicates} replicates per cell, {n_bootstrap} bootstrap samples each, {seconds / 60:.1f} min")


def run_decide(n_bootstrap, n_jobs):
    _, labels = load_tables()
    rows, criteria, scores = [], [], []
    for logger in LOGGERS:
        values = log_peaks(logger, labels)
        flags = range_end_flags(logger, labels)
        start = time.perf_counter()
        result, bootstrap = decision_rule(values, n_bootstrap, seed=(SEED_DECIDE, logger_index(logger)),
                                          n_jobs=n_jobs)
        high = cluster_labels(values).fitted == 1
        n_high_end = int(np.sum(flags & high))
        rows.append({"logger": logger, **result, "n_high": int(high.sum()), "n_high_at_range_end": n_high_end,
                     "high_group_mostly_range_end": bool(n_high_end > high.sum() / 2),
                     "seconds": time.perf_counter() - start})
        criteria.append(information_criteria(values).assign(logger=logger))
        scores.append(pd.DataFrame({"logger": logger, "null": "skewnorm",
                                    "sample": np.arange(1, len(bootstrap) + 1), "statistic": bootstrap}))
        r = rows[-1]
        print(f"{logger:<7} dip {r['dip']:.4f} p {r['p_dip']:.3f}   LR {r['lr']:.3f} p {r['p_lr']:.3f} "
              f"({r['n_at_least_as_large']} of {r['n_bootstrap']})   skew-normal a {r['a']:.3f} "
              f"start {r['start']}, below trigger {r['share_below_trigger']:.4f}   "
              f"groups: {'YES' if r['groups'] else 'no'}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "stage9_decision.csv", index=False)
    pd.concat(criteria, ignore_index=True)[["logger", *criteria[0].columns.drop("logger")]].to_csv(
        RESULTS_DIR / "stage9_information_criteria.csv", index=False)
    pd.concat(scores, ignore_index=True).to_csv(RESULTS_DIR / "stage9_bootstrap_skewnorm.csv", index=False)
    print("saved stage9_decision.csv, stage9_information_criteria.csv and stage9_bootstrap_skewnorm.csv")


def run_sensitivity(n_bootstrap, n_jobs):
    _, labels = load_tables()
    rows, scores = [], []
    for logger in LOGGERS:
        values = log_peaks(logger, labels)
        result = bootstrap_lr_test(values, "exponential", n_bootstrap, seed=(SEED_SENSITIVITY, logger_index(logger)),
                                   n_jobs=n_jobs)
        rows.append({"logger": logger, "lr": result.statistic, "n_bootstrap": n_bootstrap,
                     "n_at_least_as_large": result.n_at_least_as_large, "p_lr": result.p_value,
                     "n_bootstrap_not_converged": result.n_not_converged, **result.null})
        scores.append(pd.DataFrame({"logger": logger, "null": "exponential",
                                    "sample": np.arange(1, len(result.bootstrap) + 1),
                                    "statistic": result.bootstrap}))
        print(f"{logger:<7} exponential null, mean above log(2 g) {result.null['scale']:.3f}: "
              f"LR {result.statistic:.3f} p {result.p_value:.3f} ({result.n_at_least_as_large} of {n_bootstrap})",
              flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "stage9_sensitivity.csv", index=False)
    pd.concat(scores, ignore_index=True).to_csv(RESULTS_DIR / "stage9_bootstrap_exponential.csv", index=False)
    print("saved stage9_sensitivity.csv and stage9_bootstrap_exponential.csv")


def run_stability():
    decision = pd.read_csv(RESULTS_DIR / "stage9_decision.csv")
    if decision["n_bootstrap"].min() < N_BOOTSTRAP:
        print(f"WARNING: stage9_decision.csv comes from fewer than {N_BOOTSTRAP} bootstrap samples (a trial run)")
    _, labels = load_tables()
    frames = []
    for logger in LOGGERS:
        passed = bool(decision.loc[decision["logger"] == logger, "groups"].iloc[0])
        if not passed:
            frames.append(pd.DataFrame([{"logger": logger, "ran": False,
                                         "reason": "the logger did not pass the decision rule"}]))
            print(f"{logger:<7} did not pass the decision rule; stability not run, as registered", flush=True)
            continue
        table = stability(log_peaks(logger, labels), N_RESAMPLES, seed=(SEED_STABILITY, logger_index(logger)))
        frames.append(table.assign(logger=logger, ran=True, reason=""))
        for row in table.itertuples():
            print(f"{logger:<7} {row.group:<5} {row.n_events} events, mean Jaccard {row.mean_jaccard:.3f} over "
                  f"{row.n_resamples_used} resamples: {'stable' if row.stable else 'UNSTABLE'}", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(RESULTS_DIR / "stage9_stability.csv", index=False)
    print("saved stage9_stability.csv")


def run_compare():
    _, labels = load_tables()
    frames = []
    for logger in LOGGERS:
        values = log_peaks(logger, labels)
        y_median = load_design(logger, "full").y
        table, agree = comparison_table(values, y_median)
        frames.append(table.assign(logger=logger, n_agree=agree, n=len(values)))
        print(f"{logger:<7} cluster and median labels agree on {agree} of {len(values)} events", flush=True)
        for row in table.itertuples():
            print(f"        median {row.median_label} cluster {row.cluster_label}: {row.n_events}")
    out = pd.concat(frames, ignore_index=True)
    out[["logger", "median_label", "cluster_label", "n_events", "n_agree", "n"]].to_csv(
        RESULTS_DIR / "stage9_comparison.csv", index=False)
    print("saved stage9_comparison.csv")


def run_retrain(model, n_permutations, n_jobs, only):
    _, labels = load_tables()
    loggers = LOGGERS if only is None else (only,)
    rows = []
    for logger in loggers:
        if logger not in LOGGERS:
            raise ValueError(f"--only must be one of {LOGGERS}, got {logger!r}")
        design = load_design(logger, "full")
        values = log_peaks(logger, labels)
        start = time.perf_counter()
        perm = cluster_permutation_test(design.X, values, model, n_permutations, RANDOM_STATE, n_jobs)
        seconds = time.perf_counter() - start
        result = perm.result
        if not np.isclose(perm.score, result.n_correct / len(values), rtol=0, atol=1e-12):
            raise RuntimeError(f"{logger}/{model}: permutation score does not match the leave-one-out count")
        dummy = evaluate_with_fold_cluster_labels(design.X, values, "dummy", RANDOM_STATE)
        counts = np.bincount(result.y_fold, minlength=2)
        rows.append({"shuffle": "free", "dataset": logger, "feature_set": "full", "model": model,
                     "scheme": "loocv", "random_state": RANDOM_STATE,
                     **interval_columns(result.n_correct, len(values)),
                     **recall_columns(result.y_fold, result.y_pred),
                     **permutation_columns(perm.score, perm.permutation_scores, perm.p_value),
                     "floor": result.floor, "n_low_labels": int(counts[0]), "n_high_labels": int(counts[1]),
                     "n_single_class_folds": result.n_single_class_folds,
                     "n_shuffles_with_single_class_folds": int(np.sum(perm.single_class_folds > 0)),
                     "dummy_n_correct": dummy.n_correct, "seconds": seconds})
        write_scores(RESULTS_DIR / "stage9_permutation_scores.csv", f"{logger}/full/{model}",
                     perm.permutation_scores)
        r = rows[-1]
        print(f"{logger:<7} {model:<4} {r['n_correct']}/{r['n_samples']} ({r['ci_low']:.3f} to {r['ci_high']:.3f})"
              f"  floor {r['floor']:.3f} ({r['n_low_labels']} low, {r['n_high_labels']} high)  "
              f"p {r['p_value']:.4f} ({r['n_at_least_as_good']} of {r['n_permutations']})  "
              f"dummy {r['dummy_n_correct']}/{r['n_samples']}  one-class folds {r['n_single_class_folds']}  "
              f"{seconds / 60:.1f} min", flush=True)
    write_rows(RETRAIN_PATH, rows, RETRAIN_ORDER)
    print(f"saved {RETRAIN_PATH} and stage9_permutation_scores.csv")


def run_table():
    table = pd.read_csv(RETRAIN_PATH)
    if len(table) != RETRAIN_FAMILY_SIZE:
        raise RuntimeError(f"expected {RETRAIN_FAMILY_SIZE} retraining rows, found {len(table)}")
    for row in table.itertuples():
        low, high = clopper_pearson(int(row.n_correct), int(row.n_samples))
        if not (np.isclose(low, row.ci_low, rtol=0, atol=1e-9) and np.isclose(high, row.ci_high, rtol=0, atol=1e-9)):
            raise RuntimeError(f"interval for row {row.Index} does not match its count")
    table["p_bonferroni"] = bonferroni(table["p_value"].to_numpy())
    table["p_at_floor"] = np.isclose(table["p_value"], 1 / (table["n_permutations"] + 1), rtol=0, atol=1e-12)
    table["meets_reading_rule"] = (table["p_bonferroni"] <= ALPHA) & (table["ci_low"] > table["floor"])
    table.to_csv(RESULTS_DIR / "stage9_retraining_table.csv", index=False)
    if (table["n_permutations"] < N_PERMUTATIONS).any():
        print(f"WARNING: some p-values come from fewer than {N_PERMUTATIONS} shuffles (a trial run)")
    for row in table.itertuples():
        bound = "<=" if row.p_at_floor else "= "
        print(f"{row.dataset:<7}{row.model:<4}{row.n_correct:>3}/{row.n_samples:<3} floor {row.floor:.3f}  "
              f"p {bound}{row.p_value:.3f}  Bonferroni {bound}{row.p_bonferroni:.3f}  "
              f"rule {'met' if row.meets_reading_rule else 'NOT met'}", flush=True)
    print("saved stage9_retraining_table.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", choices=["describe", "simulate", "decide", "sensitivity", "stability", "compare",
                                        "retrainsvm", "retrainrf", "table"])
    parser.add_argument("--shuffles", type=int, default=N_PERMUTATIONS,
                        help="bootstrap samples or shuffles per test; every reported result uses 999")
    parser.add_argument("--replicates", type=int, default=N_REPLICATES,
                        help="replicates per simulation cell; the registered number is 200")
    parser.add_argument("--only", default=None, help="run one logger of a retraining job, bottom or top")
    parser.add_argument("--jobs", type=int, default=-1, help="processor cores (default: all)")
    args = parser.parse_args()
    if args.shuffles < 1 or args.replicates < 1:
        parser.error("--shuffles and --replicates must be at least 1")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.job == "describe":
        run_describe()
    elif args.job == "simulate":
        run_simulate(args.shuffles, args.replicates, args.jobs)
    elif args.job == "decide":
        run_decide(args.shuffles, args.jobs)
    elif args.job == "sensitivity":
        run_sensitivity(args.shuffles, args.jobs)
    elif args.job == "stability":
        run_stability()
    elif args.job == "compare":
        run_compare()
    elif args.job == "retrainsvm":
        run_retrain("svm", args.shuffles, args.jobs, args.only)
    elif args.job == "retrainrf":
        run_retrain("rf", args.shuffles, args.jobs, args.only)
    elif args.job == "table":
        run_table()


if __name__ == "__main__":
    main()
