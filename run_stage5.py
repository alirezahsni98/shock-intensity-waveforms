"""Run the Stage 5 sweep and write the results table.

Written 22 September 2026. Runs every combination of dataset, feature set,
model and cross-validation scheme across a list of seeds. Writes one row per
run to outputs/results/stage5_runs.csv and a per-configuration summary, with
the seed range rather than a single figure, to outputs/results/stage5_summary.csv.

Run from the project root. A single seed first, which is quick:
    python run_stage5.py --seeds 0
Then the full sweep:
    python run_stage5.py
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from shockshape.datasets import FEATURE_SETS, load_design
from shockshape.models import MODELS, SCHEMES, evaluate

DATASET_ORDER = ("bottom", "top", "pooled")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_OUTPUT_DIR = Path("outputs/results")

RUNS_NAME = "stage5_runs.csv"
SUMMARY_NAME = "stage5_summary.csv"


def run_sweep(seeds, output_dir):
    """Run every configuration across every seed and write two CSVs."""
    seeds = list(dict.fromkeys(int(seed) for seed in seeds))
    if not seeds:
        raise ValueError("at least one seed is needed")

    designs = {}
    for dataset in DATASET_ORDER:
        for feature_set in FEATURE_SETS:
            designs[(dataset, feature_set)] = load_design(
                dataset=dataset, feature_set=feature_set
            )

    total = len(designs) * len(MODELS) * len(SCHEMES) * len(seeds)
    rows = []
    done = 0
    started = time.perf_counter()

    for (dataset, feature_set), design in designs.items():
        for model in MODELS:
            for scheme in SCHEMES:
                for seed in seeds:
                    run_started = time.perf_counter()
                    result = evaluate(
                        design, model=model, scheme=scheme, random_state=seed
                    )
                    elapsed = time.perf_counter() - run_started
                    true_low, false_high, false_low, true_high = (
                        result.confusion.ravel()
                    )
                    rows.append(
                        {
                            "dataset": dataset,
                            "feature_set": feature_set,
                            "model": model,
                            "scheme": scheme,
                            "seed": seed,
                            "accuracy": result.accuracy,
                            "no_information_rate": result.no_information_rate,
                            "n_samples": result.n_samples,
                            "n_folds": result.n_folds,
                            "mean_fold_accuracy": result.mean_fold_accuracy,
                            "true_low": int(true_low),
                            "false_high": int(false_high),
                            "false_low": int(false_low),
                            "true_high": int(true_high),
                            "seconds": elapsed,
                        }
                    )
                    done += 1
                    print(f"[{done:3d}/{total}] {result.describe()}  [{elapsed:.2f} s]")

    runs = pd.DataFrame(rows)

    if len(runs) != total:
        raise ValueError(f"expected {total} runs, collected {len(runs)}")
    if not runs["accuracy"].between(0.0, 1.0).all():
        raise ValueError("an accuracy fell outside [0, 1]")
    if (runs["true_low"] + runs["false_high"] + runs["false_low"] + runs["true_high"]
            != runs["n_samples"]).any():
        raise ValueError("a confusion matrix does not account for every event")

    summary = runs.groupby(
        ["dataset", "feature_set", "model", "scheme"], as_index=False, sort=False
    ).agg(
        n_seeds=("seed", "nunique"),
        accuracy_min=("accuracy", "min"),
        accuracy_median=("accuracy", "median"),
        accuracy_max=("accuracy", "max"),
        no_information_rate=("no_information_rate", "first"),
        n_samples=("n_samples", "first"),
        n_folds=("n_folds", "first"),
        seconds=("seconds", "sum"),
    )
    summary["accuracy_range"] = summary["accuracy_max"] - summary["accuracy_min"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output_dir / RUNS_NAME, index=False)
    summary.to_csv(output_dir / SUMMARY_NAME, index=False)

    print("")
    print(summary.to_string(index=False))
    print("")
    print(f"wrote {output_dir / RUNS_NAME} ({len(runs)} rows)")
    print(f"wrote {output_dir / SUMMARY_NAME} ({len(summary)} rows)")
    print(f"total wall clock: {time.perf_counter() - started:.1f} s")

    return runs, summary


def main():
    parser = argparse.ArgumentParser(description="Run the Stage 5 sweep.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="random seeds to run, for example --seeds 0 1 2",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="directory for the two CSVs",
    )
    args = parser.parse_args()

    print(
        f"numpy {np.__version__}, pandas {pd.__version__}, "
        f"scikit-learn {sklearn.__version__}"
    )
    print(f"seeds: {args.seeds}")
    print("")
    run_sweep(args.seeds, args.output_dir)


if __name__ == "__main__":
    main()
    