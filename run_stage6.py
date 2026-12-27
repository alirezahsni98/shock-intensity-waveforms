"""Stage 6: permutation tests, exact intervals and feature importance.

Written 23 September 2026. This script attaches a permutation p-value and a
Clopper-Pearson interval to every configuration the report quotes, and measures
permutation importance on the primary dataset. It does one job per run, chosen
on the command line:

    python run_stage6.py svm
    python run_stage6.py rf
    python run_stage6.py importance
    python run_stage6.py nopeak
    python run_stage6.py withindate
    python run_stage6.py table

The svm and rf runs cover Top, Bottom and pooled, each with the full and the
strict feature set, all under leave-one-out at seed 0. They run one model at a
time because the forest takes far longer than the SVM and a failure part way
through the forest should not cost the SVM results. Each writes two CSVs into
outputs/results/. stage6_permutation_<model>.csv holds one row per
configuration with the accuracy, the interval and the p-value.
stage6_permutation_scores_<model>.csv holds the accuracy of every shuffled
dataset, one column per configuration, so the null distributions can be plotted
later without rerunning the shuffles.

The interval is computed from the count of correct predictions returned by
evaluate, the function that produced the Stage 5 table, and the permutation
test is run separately through permutation_test. The script stops if the two
disagree about the accuracy, because that would mean the p-value and the
interval describe different models. For the forest this means both describe
seed 0, which was fixed before any result existed, and the Stage 5 seed range
is reported beside it rather than replaced by it. The shuffles run on all
processor cores, which the test suite shows gives the same shuffled scores as
a single core.

The importance run covers Bottom only, for both models and both feature sets.
Bottom is the primary dataset and the only one on which every configuration
beats chance, and comparing the full and strict sets shows whether removing
crest_factor moves the models' reliance onto features correlated with it. Top
is left out because its models are not distinguishable from chance, and pooled
because its spectral features also carry which sensor recorded an event. The
run writes stage6_importance.csv, with one row per feature per held-out fold,
and stage6_importance_summary.csv, with one row per feature per configuration.

The nopeak run is a post-hoc sensitivity analysis, chosen after the importance
results showed that once crest_factor is removed both models turn to the three
features most correlated with it. It asks whether any predictive information
is left in the waveforms once peakedness is taken out entirely. Its settings
were fixed before it was first run. The peakedness features are those with a
Spearman correlation of at least 0.85 in size with crest_factor on Bottom:
crest_factor itself, frac_above_half_peak, skew_mag and kurtosis_mag. The
cut-off sits in the gap between kurtosis_mag at 0.892 and spectral_entropy at
0.755, so spectral_entropy stays in the remaining eight features even though it
is moderately correlated with crest_factor. The list is written out below and
checked against the cut-off on every run, so the two cannot drift apart, and
the reduced design is built from the full Bottom design inside this script, so
the Stage 5 loading code is unchanged. The run uses both models, leave-one-out
at seed 0 and 999 shuffles, the same method as every other reported figure, and
writes stage6_permutation_nopeak.csv and stage6_permutation_scores_nopeak.csv.
Its p-value is one more test alongside the other twelve when multiple
comparisons are addressed. How the result would be read was also fixed before
the first run: it counts as evidence of predictive information beyond
peakedness only if the p-value is at most 0.05 and the lower bound of the
interval is above Bottom's 0.500 floor, and the report states the result
whichever way it falls.

The withindate run addresses the exchangeability assumption behind every
p-value above. Those shuffles move labels freely across all events, which
treats the events as interchangeable under the null hypothesis, but events on
the same date may share an operational cause. The withindate run repeats the
permutation test with labels shuffled only among events on the same date, so
every shuffled dataset keeps whatever link between date and severity the real
data has. On Bottom the 50 events fall on 13 dates, and 9 of those dates hold
both classes and 44 of the events, so 6 events on single-class dates keep their
labels in every shuffle and the rest can move. The run covers Bottom with both
models, on the full set and on the nopeak set, under the same leave-one-out
folds, seed 0 and 999 shuffles as the free runs, and writes
stage6_permutation_withindate.csv and stage6_permutation_scores_withindate.csv.
How the result would be read was fixed before the first run: if a
configuration's within-date p-value is at most 0.05, date clustering does not
explain its result, and if it is larger, the report states that the evidence
for that configuration depends on treating events on the same date as
independent. The within-date and free p-values are reported side by side
either way.

The table job runs nothing new. It reads the four permutation summaries written
by the jobs above, checks that they hold the eighteen p-values the report
quotes, recomputes every interval from its count as a check, and writes
stage6_results_table.csv with the multiple-comparison corrections beside the
raw p-values. The eighteen p-values are treated as one family, because the
report quotes all of them. Bonferroni is the primary correction, because each
p-value supports a claim in the report and the target is the chance of making
even one false claim; Stage 4 made Benjamini-Hochberg primary for the opposite
reason, since its screen produced a shortlist rather than claims. Bonferroni
also holds whatever the dependence between the tests, and these tests share
the same events. Benjamini-Hochberg is reported beside it. Both come from the
tested functions in screen.py. A raw p-value of 0.001 is the smallest that 999
shuffles can give, so p_at_floor marks those rows, and their corrected values
are upper bounds rather than estimates.

All files are rewritten after each configuration finishes, so an interrupted
run keeps what it completed. Run the script from the project root.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from shockshape.datasets import load_design
from shockshape.models import evaluate
from shockshape.screen import benjamini_hochberg, bonferroni
from shockshape.validation import (
    clopper_pearson,
    fold_permutation_importance,
    permutation_test,
)

DATASETS = ["bottom", "top", "pooled"]
FEATURE_SETS = ["full", "strict"]
SCHEME = "loocv"
RANDOM_STATE = 0
N_PERMUTATIONS = 999
N_JOBS = -1

IMPORTANCE_DATASET = "bottom"
IMPORTANCE_MODELS = ["svm", "rf"]
N_SPLIT_REPEATS = 10
N_IMPORTANCE_REPEATS = 20

NOPEAK_DATASET = "bottom"
NOPEAK_FEATURE_SET = "nopeak"
NOPEAK_MODELS = ["svm", "rf"]
PEAKEDNESS_FEATURES = ["crest_factor", "frac_above_half_peak", "skew_mag", "kurtosis_mag"]
PEAKEDNESS_CUTOFF = 0.85

WITHINDATE_DATASET = "bottom"
WITHINDATE_MODELS = ["svm", "rf"]

TABLE_SOURCES = ["svm", "rf", "nopeak", "withindate"]
TABLE_FAMILY_SIZE = 18

RESULTS_DIR = Path("outputs/results")


def run_configuration(design, model, shuffle="free"):
    dataset, feature_set = design.dataset, design.feature_set
    result = evaluate(design, model, SCHEME, RANDOM_STATE)
    y_true = np.asarray(result.y_true)
    y_pred = np.asarray(result.y_pred)
    n_samples = len(y_true)
    n_correct = int(np.sum(y_true == y_pred))
    ci_low, ci_high = clopper_pearson(n_correct, n_samples)

    start = time.perf_counter()
    perm = permutation_test(design, model, SCHEME, N_PERMUTATIONS, RANDOM_STATE,
                            n_jobs=N_JOBS, shuffle=shuffle)
    seconds = time.perf_counter() - start

    if not np.isclose(perm.score, n_correct / n_samples, rtol=0, atol=1e-12):
        raise RuntimeError(
            f"{dataset}/{feature_set}/{model}: permutation score {perm.score} "
            f"does not match evaluate accuracy {n_correct}/{n_samples}"
        )

    row = {
        "dataset": dataset,
        "feature_set": feature_set,
        "model": model,
        "scheme": SCHEME,
        "random_state": RANDOM_STATE,
        "n_samples": n_samples,
        "n_correct": n_correct,
        "accuracy": n_correct / n_samples,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_permutations": perm.n_permutations,
        "n_at_least_as_good": int(np.sum(perm.permutation_scores >= perm.score)),
        "p_value": perm.p_value,
        "shuffled_mean": float(np.mean(perm.permutation_scores)),
        "shuffled_max": float(np.max(perm.permutation_scores)),
        "seconds": seconds,
    }
    return row, perm.permutation_scores


def run_permutations(model):
    summary_path = RESULTS_DIR / f"stage6_permutation_{model}.csv"
    scores_path = RESULTS_DIR / f"stage6_permutation_scores_{model}.csv"

    rows = []
    scores = pd.DataFrame({"permutation": np.arange(1, N_PERMUTATIONS + 1)})
    for dataset in DATASETS:
        for feature_set in FEATURE_SETS:
            design = load_design(dataset, feature_set)
            row, permutation_scores = run_configuration(design, model)
            rows.append(row)
            scores[f"{dataset}_{feature_set}"] = permutation_scores
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            scores.to_csv(scores_path, index=False)
            print_permutation_row(row)


def print_permutation_row(row):
    print(
        f"{row['dataset']:<7}{row['feature_set']:<7}{row['model']:<4}"
        f"{row['n_correct']:>3}/{row['n_samples']:<3}= {row['accuracy']:.3f}  "
        f"CI {row['ci_low']:.3f} to {row['ci_high']:.3f}  "
        f"p {row['p_value']:.4f} ({row['n_at_least_as_good']} of {N_PERMUTATIONS})  "
        f"shuffled mean {row['shuffled_mean']:.3f} max {row['shuffled_max']:.3f}  "
        f"{row['seconds']:.1f} s",
        flush=True,
    )


def load_nopeak_design():
    full = load_design(NOPEAK_DATASET, "full")
    rho = full.X.corr(method="spearman")["crest_factor"].abs()
    above_cutoff = sorted(rho[rho >= PEAKEDNESS_CUTOFF].index)
    if above_cutoff != sorted(PEAKEDNESS_FEATURES):
        raise RuntimeError(
            f"features with |rho| >= {PEAKEDNESS_CUTOFF} against crest_factor are "
            f"{above_cutoff}, not the listed {sorted(PEAKEDNESS_FEATURES)}"
        )
    return full._replace(X=full.X.drop(columns=PEAKEDNESS_FEATURES),
                         feature_set=NOPEAK_FEATURE_SET)


def run_nopeak():
    summary_path = RESULTS_DIR / "stage6_permutation_nopeak.csv"
    scores_path = RESULTS_DIR / "stage6_permutation_scores_nopeak.csv"

    design = load_nopeak_design()
    print(f"{NOPEAK_DATASET} without peakedness, {design.X.shape[1]} features: "
          f"{', '.join(design.X.columns)}", flush=True)
    rows = []
    scores = pd.DataFrame({"permutation": np.arange(1, N_PERMUTATIONS + 1)})
    for model in NOPEAK_MODELS:
        row, permutation_scores = run_configuration(design, model)
        rows.append(row)
        scores[model] = permutation_scores
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        scores.to_csv(scores_path, index=False)
        print_permutation_row(row)


def run_withindate():
    summary_path = RESULTS_DIR / "stage6_permutation_withindate.csv"
    scores_path = RESULTS_DIR / "stage6_permutation_scores_withindate.csv"

    designs = [load_design(WITHINDATE_DATASET, "full"), load_nopeak_design()]
    print(f"{WITHINDATE_DATASET}: labels shuffled only among events on the same date",
          flush=True)
    rows = []
    scores = pd.DataFrame({"permutation": np.arange(1, N_PERMUTATIONS + 1)})
    for design in designs:
        for model in WITHINDATE_MODELS:
            row, permutation_scores = run_configuration(design, model, shuffle="within_dates")
            row = {"shuffle": "within_dates", **row}
            rows.append(row)
            scores[f"{design.feature_set}_{model}"] = permutation_scores
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            scores.to_csv(scores_path, index=False)
            print_permutation_row(row)


def build_results_table():
    frames = []
    for source in TABLE_SOURCES:
        frame = pd.read_csv(RESULTS_DIR / f"stage6_permutation_{source}.csv")
        if "shuffle" not in frame.columns:
            frame.insert(0, "shuffle", "free")
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    if len(table) != TABLE_FAMILY_SIZE:
        raise RuntimeError(f"expected {TABLE_FAMILY_SIZE} p-values, found {len(table)}")

    for row in table.itertuples():
        low, high = clopper_pearson(int(row.n_correct), int(row.n_samples))
        if not (np.isclose(low, row.ci_low, rtol=0, atol=1e-9)
                and np.isclose(high, row.ci_high, rtol=0, atol=1e-9)):
            raise RuntimeError(f"interval for row {row.Index} does not match its count")

    p_values = table["p_value"].to_numpy()
    floor = 1 / (table["n_permutations"].to_numpy() + 1)
    table["p_at_floor"] = np.isclose(p_values, floor, rtol=0, atol=1e-12)
    table["p_bonferroni"] = bonferroni(p_values)
    table["p_benjamini_hochberg"] = benjamini_hochberg(p_values)
    columns = ["shuffle", "dataset", "feature_set", "model", "n_correct", "n_samples",
               "accuracy", "ci_low", "ci_high", "n_permutations", "n_at_least_as_good",
               "p_value", "p_at_floor", "p_bonferroni", "p_benjamini_hochberg"]
    return table[columns]


def run_table():
    table = build_results_table()
    table.to_csv(RESULTS_DIR / "stage6_results_table.csv", index=False)
    for row in table.itertuples():
        bound = "<=" if row.p_at_floor else "= "
        print(
            f"{row.shuffle:<13}{row.dataset:<7}{row.feature_set:<7}{row.model:<4}"
            f"{row.n_correct:>3}/{row.n_samples:<3}= {row.accuracy:.3f}  "
            f"CI {row.ci_low:.3f} to {row.ci_high:.3f}  p {bound}{row.p_value:.3f}  "
            f"Bonferroni {bound}{row.p_bonferroni:.3f}  BH {bound}{row.p_benjamini_hochberg:.4f}",
            flush=True,
        )


def summarise_importance(folds):
    keys = ["dataset", "feature_set", "model", "feature"]
    summary = folds.groupby(keys, sort=False).agg(
        mean_importance=("importance", "mean"),
        sd_across_folds=("importance", "std"),
        share_of_folds_positive=("importance", lambda values: float(np.mean(values > 0))),
        n_folds=("importance", "size"),
        mean_baseline_accuracy=("baseline_accuracy", "mean"),
    ).reset_index()
    return summary


def run_importance():
    folds_path = RESULTS_DIR / "stage6_importance.csv"
    summary_path = RESULTS_DIR / "stage6_importance_summary.csv"

    tables = []
    for model in IMPORTANCE_MODELS:
        for feature_set in FEATURE_SETS:
            design = load_design(IMPORTANCE_DATASET, feature_set)
            start = time.perf_counter()
            folds = fold_permutation_importance(
                design, model, N_SPLIT_REPEATS, n_repeats=N_IMPORTANCE_REPEATS,
                random_state=RANDOM_STATE,
            )
            seconds = time.perf_counter() - start
            tables.append(folds)
            all_folds = pd.concat(tables, ignore_index=True)
            summary = summarise_importance(all_folds)
            all_folds.to_csv(folds_path, index=False)
            summary.to_csv(summary_path, index=False)

            this = summary[(summary["model"] == model) & (summary["feature_set"] == feature_set)]
            this = this.sort_values("mean_importance", ascending=False)
            print(
                f"{IMPORTANCE_DATASET} {feature_set} {model}: mean held-out accuracy "
                f"{folds['baseline_accuracy'].mean():.3f} over {len(this['n_folds'])} features "
                f"x {int(this['n_folds'].iloc[0])} folds, {seconds:.1f} s",
                flush=True,
            )
            for _, row in this.iterrows():
                print(
                    f"    {row['feature']:<24}{row['mean_importance']:>7.3f}"
                    f"  sd {row['sd_across_folds']:.3f}"
                    f"  positive in {row['share_of_folds_positive']:.0%} of folds",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", choices=["svm", "rf", "importance", "nopeak", "withindate",
                                        "table"])
    job = parser.parse_args().job

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if job == "importance":
        run_importance()
    elif job == "nopeak":
        run_nopeak()
    elif job == "withindate":
        run_withindate()
    elif job == "table":
        run_table()
    else:
        run_permutations(job)


if __name__ == "__main__":
    main()
