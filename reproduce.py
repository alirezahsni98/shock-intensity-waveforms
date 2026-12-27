"""Run the whole project from the raw exports and check the results against the committed ones.

Written 28 September 2026 for the Stage 7 exit gate, which asks that someone
else can run the project end to end from a clean checkout. The design was
committed in outputs/notes/stage7_decisions.md before this script existed.

    python reproduce.py            quick mode, the default
    python reproduce.py --full     every job, including the seven slowest

The script runs the stage scripts themselves, in the order the README gives,
each as its own process, and stops at the first one that fails. Quick mode runs
Stages 1 to 5, the Stage 6 jobs svm, importance and table, both Stage 7 jobs,
the Stage 8 jobs gravity, nullshape, gravitysvm, benchmark, sensorsvm,
foldlabels, errors and table, the Stage 9 jobs describe, decide, sensitivity,
stability, compare, retrainsvm and table, and the test suite. It reuses the
committed results of the Stage 6 jobs rf, nopeak and withindate, which together
took about nine hours on my laptop, of the Stage 8 jobs gravityrf and sensorrf,
which took about two and a half hours on six cores of the department server,
and of the Stage 9 jobs simulate and retrainrf, which took about two and a half
hours on the same six cores. Full mode runs those seven as well. The script says
at the start which results it is reusing. (Updated 5 November 2026: Stage 8
added. Updated 13 November 2026: Stage 9 added.)

When the stages have run, every results CSV tracked in git under outputs/ is
compared with its version at HEAD. Text and whole numbers must match exactly and
decimals to within 1e-9; the seconds column, which records how long a run took,
is left out. One file, stage9_permutation_scores.csv, holds the shuffled scores
of four configurations, and rerunning one job moves that job's rows to the end,
so the rows of that file are sorted by configuration and shuffle before the
comparison; every other file is compared row by row as written. The script
prints one line per file and exits with an error if any file differs. Figures
are listed for someone to look at rather than compared, because how they render
depends on the matplotlib version and the fonts.

Before running anything it stops if a tracked file has uncommitted changes,
because the run overwrites committed outputs and the comparison is against the
last commit, and it stops if either raw .xlsx file is missing from data/. It
prints the Python version and the versions of the main packages, and warns
without stopping if any differs from requirements.txt. It must be run with the
environment from requirements.txt installed and the package installed with
pip install -e . (see the README).
"""

import argparse
import io
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

QUICK_STEPS = [
    ["run_stage1.py"],
    ["run_stage2.py"],
    ["run_stage3.py"],
    ["run_stage4.py"],
    ["run_stage5.py"],
    ["run_stage6.py", "svm"],
    ["run_stage6.py", "importance"],
    ["run_stage6.py", "table"],
    ["run_stage7.py", "shocks"],
    ["run_stage7.py", "environment"],
    ["run_stage8.py", "gravity"],
    ["run_stage8.py", "nullshape"],
    ["run_stage8.py", "gravitysvm"],
    ["run_stage8.py", "benchmark"],
    ["run_stage8.py", "sensorsvm"],
    ["run_stage8.py", "foldlabels"],
    ["run_stage8.py", "errors"],
    ["run_stage8.py", "table"],
    ["run_stage9.py", "describe"],
    ["run_stage9.py", "decide"],
    ["run_stage9.py", "sensitivity"],
    ["run_stage9.py", "stability"],
    ["run_stage9.py", "compare"],
    ["run_stage9.py", "retrainsvm"],
    ["run_stage9.py", "table"],
]
FULL_STEPS = [
    ["run_stage1.py"],
    ["run_stage2.py"],
    ["run_stage3.py"],
    ["run_stage4.py"],
    ["run_stage5.py"],
    ["run_stage6.py", "svm"],
    ["run_stage6.py", "rf"],
    ["run_stage6.py", "importance"],
    ["run_stage6.py", "nopeak"],
    ["run_stage6.py", "withindate"],
    ["run_stage6.py", "table"],
    ["run_stage7.py", "shocks"],
    ["run_stage7.py", "environment"],
    ["run_stage8.py", "gravity"],
    ["run_stage8.py", "nullshape"],
    ["run_stage8.py", "gravitysvm"],
    ["run_stage8.py", "gravityrf"],
    ["run_stage8.py", "benchmark"],
    ["run_stage8.py", "sensorsvm"],
    ["run_stage8.py", "sensorrf"],
    ["run_stage8.py", "foldlabels"],
    ["run_stage8.py", "errors"],
    ["run_stage8.py", "table"],
    ["run_stage9.py", "describe"],
    ["run_stage9.py", "simulate"],
    ["run_stage9.py", "decide"],
    ["run_stage9.py", "sensitivity"],
    ["run_stage9.py", "stability"],
    ["run_stage9.py", "compare"],
    ["run_stage9.py", "retrainsvm"],
    ["run_stage9.py", "retrainrf"],
    ["run_stage9.py", "table"],
]
REUSED_IN_QUICK_MODE = {
    "outputs/results/stage6_permutation_rf.csv",
    "outputs/results/stage6_permutation_scores_rf.csv",
    "outputs/results/stage6_permutation_nopeak.csv",
    "outputs/results/stage6_permutation_scores_nopeak.csv",
    "outputs/results/stage6_permutation_withindate.csv",
    "outputs/results/stage6_permutation_scores_withindate.csv",
    "outputs/results/stage8_permutation_gravity_rf.csv",
    "outputs/results/stage8_permutation_scores_gravity_rf.csv",
    "outputs/results/stage8_permutation_withinsensor_rf.csv",
    "outputs/results/stage8_permutation_scores_withinsensor_rf.csv",
    "outputs/results/stage9_simulation.csv",
    "outputs/results/stage9_simulation_replicates.csv",
}
ORDER_FREE = {"outputs/results/stage9_permutation_scores.csv": ["configuration", "permutation"]}
TIMING_COLUMNS = {"seconds"}
TOLERANCE = 1e-9
PYTHON_USED = "3.12.10"
KEY_PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib", "openpyxl", "diptest"]


def git(*args):
    """Run a git command in the project root and return its standard output as text; stop if git fails."""
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout


def check_working_tree():
    changed = git("status", "--porcelain", "--untracked-files=no").strip()
    if changed:
        sys.exit(
            "Tracked files have uncommitted changes. This run overwrites committed outputs and compares them with "
            "the last commit, so commit or discard these first:\n" + changed
        )
    print(f"working tree clean at {git('rev-parse', '--short', 'HEAD').strip()}")


def check_data():
    try:
        import shockshape
        from shockshape.config import SENSORS
    except ImportError:
        sys.exit("The shockshape package is not installed. Run pip install -e . from the project root first.")
    installed_from = Path(shockshape.__file__).resolve().parent
    if installed_from != ROOT / "src" / "shockshape":
        sys.exit(
            f"shockshape is installed from {installed_from}, not from this checkout. Every stage would run that "
            f"copy's code and data. Create a fresh environment here and run pip install -e . in this folder."
        )
    missing = [sensor.path for sensor in SENSORS if not sensor.path.exists()]
    if missing:
        names = "\n".join(f"    {path.name}" for path in missing)
        sys.exit(
            "The raw exports are not in git and have to be copied into data/ by hand. Missing:\n" + names
        )
    print("raw exports found in data/")


def report_versions():
    python = platform.python_version()
    note = "" if python == PYTHON_USED else f"   (the results were produced with {PYTHON_USED})"
    print(f"Python {python}{note}")

    pinned = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            name, version = line.strip().split("==", 1)
            pinned[name.lower()] = version

    mismatches = 0
    for name in KEY_PACKAGES:
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "not installed"
        expected = pinned.get(name.lower(), "not pinned")
        flag = "" if installed == expected else f"   WARNING: requirements.txt pins {expected}"
        mismatches += bool(flag)
        print(f"    {name:<14}{installed}{flag}")
    if mismatches:
        print("Some versions differ from requirements.txt. The run continues; the comparison at the end decides "
              "whether the results reproduced.")


def run_steps(steps):
    for step in steps:
        label = " ".join(step)
        print(f"\n=== {label}", flush=True)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, *step], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"{label} failed with exit code {result.returncode}; stopping here.")
        print(f"=== {label} finished in {time.perf_counter() - started:.0f} s", flush=True)

    print("\n=== test suite", flush=True)
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"], cwd=ROOT)
    if result.returncode != 0:
        sys.exit("The test suite failed; stopping here.")


def compare_tables(committed, regenerated):
    """Return None if the two tables agree, or a short reason if they do not.

    Convention: the timing columns are dropped from both sides, the remaining columns must be the same and in the same
    order, numeric columns must agree to within TOLERANCE (missing values count as equal), and every other column must
    match exactly as text.
    """
    committed = committed.drop(columns=[c for c in committed.columns if c in TIMING_COLUMNS])
    regenerated = regenerated.drop(columns=[c for c in regenerated.columns if c in TIMING_COLUMNS])

    if list(committed.columns) != list(regenerated.columns):
        return "different columns"
    if committed.shape != regenerated.shape:
        return f"different shape, {committed.shape} committed against {regenerated.shape} now"

    for column in committed.columns:
        old, new = committed[column], regenerated[column]
        if pd.api.types.is_numeric_dtype(old) and pd.api.types.is_numeric_dtype(new):
            old_values, new_values = old.to_numpy(dtype=float), new.to_numpy(dtype=float)
            if not np.allclose(old_values, new_values, rtol=0.0, atol=TOLERANCE, equal_nan=True):
                worst = np.nanmax(np.abs(old_values - new_values))
                return f"column {column} differs by up to {worst:.3g}"
        elif not old.astype(str).equals(new.astype(str)):
            return f"column {column} differs"
    return None


def verify(reused):
    print("\n=== comparing regenerated results with the committed ones")
    tracked = [p for p in git("ls-files", "outputs").splitlines() if p.endswith(".csv")]
    failures = 0
    for path in tracked:
        if path in reused:
            print(f"    reused       {path}")
            continue
        committed = pd.read_csv(io.StringIO(git("show", f"HEAD:{path}")))
        regenerated = pd.read_csv(ROOT / path)
        if path in ORDER_FREE:
            keys = ORDER_FREE[path]
            committed = committed.sort_values(keys, ignore_index=True)
            regenerated = regenerated.sort_values(keys, ignore_index=True)
        reason = compare_tables(committed, regenerated)
        if reason is None:
            print(f"    matches      {path}")
        else:
            failures += 1
            print(f"    DIFFERS      {path}: {reason}")

    figures = [p for p in git("ls-files", "outputs").splitlines() if p.endswith((".png", ".pdf"))]
    print("\nFigures to look at, not compared:")
    for path in figures:
        print(f"    {path}")

    if failures:
        sys.exit(f"\n{failures} of {len(tracked) - len(reused & set(tracked))} recomputed results files differ "
                 f"from the committed ones.")
    print(f"\nAll {len(tracked) - len(reused & set(tracked))} recomputed results files match the committed ones.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true",
                        help="also rerun the seven slowest jobs, three in Stage 6, two in Stage 8 and two in "
                             "Stage 9 "
                             "(many hours; best run on the server)")
    full = parser.parse_args().full

    check_working_tree()
    check_data()
    report_versions()

    if full:
        print("\nFULL MODE: every stage and every job is recomputed.")
        steps, reused = FULL_STEPS, set()
    else:
        print("\nQUICK MODE: the committed results of the Stage 6 jobs rf, nopeak and withindate, the Stage 8 "
              "jobs gravityrf and sensorrf and the Stage 9 jobs simulate and retrainrf are reused, not recomputed:")
        for path in sorted(REUSED_IN_QUICK_MODE):
            print(f"    {path}")
        steps, reused = QUICK_STEPS, REUSED_IN_QUICK_MODE

    started = time.perf_counter()
    run_steps(steps)
    verify(reused)
    print(f"total time {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
