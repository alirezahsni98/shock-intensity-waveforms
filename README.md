# Shock Intensity from Waveform Shape

Can the shape of a recorded shock tell you how strong the shock was? Data loggers that travel with goods often store a short record only when the acceleration crosses a threshold. I tested whether the form of such a record carries information about the intensity of the shock, and whether the intensities fall into natural groups.

This is my M.Sc. project at the Department of Food Informatics, University of Hohenheim.

![One recorded shock: the three axes above, and the magnitude with its peak and RMS below](outputs/figures/example_event.png)

*One recorded shock from logger 1. The crest factor, the feature the models rely on most, is the peak divided by the RMS.*

## What I did

1. **Data.** 75 shock events from two data loggers in two cars. Each event has 40 samples on three axes.
2. **Features.** Twelve numbers describe the form of each waveform, such as the crest factor, the skewness and the spectral centroid.
3. **Label.** Each event is "low" or "high", depending on whether its peak lies below or above the median peak of its own logger.
4. **Models.** A support vector machine and a random forest predict the label, evaluated with leave-one-out cross-validation.
5. **Checks.** Permutation tests with a Bonferroni correction over 32 tests, a comparison with a rule that uses one feature, and a repeat with gravity removed from the records.
6. **Groups.** Hartigans' dip test and a bootstrap test ask whether the peaks form natural groups.

## What I found

| | Logger 1 (50 events) | 95 % interval | Logger 2 (25 events) | 95 % interval |
|---|---|---|---|---|
| Support vector machine | 42 of 50 | 0.709 to 0.928 | 17 of 25 | 0.465 to 0.851 |
| Random forest | 45 of 50 | 0.782 to 0.967 | 18 of 25 | 0.506 to 0.879 |
| Rule with the crest factor alone | 48 of 50 | 0.863 to 0.995 | 20 of 25 | 0.593 to 0.932 |

The intervals are Clopper-Pearson intervals for the accuracy. Every number is in `outputs/results/stage8_results_table.csv`.

- **Logger 1:** all three beat chance after the correction. One feature does at least as well as the trained models.
- **Logger 2:** none of the three can be told apart from chance after the correction. With 25 events, this does not show that there is no information in the data.
- **Gravity:** gravity alone can produce the raw link between the crest factor and the peak. With gravity removed, the models still get 41 of 50 (0.686 to 0.914) and 42 of 50 (0.709 to 0.928) on logger 1.
- **Natural groups:** I found no evidence of them on either logger. The test could detect only groups that lie far apart.

## What this does not show

- The label is the peak of the same record that the features come from. The results do not show that form predicts intensity independently of size.
- Nothing here measures damage. "High" means the upper half of what one logger recorded, not a damage threshold.
- The accuracies are cross-validated on a small dataset. There is no separate test set.

## Run it yourself

I used Python 3.12. From the project folder:

```
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python run_stage1.py              # reads the raw exports; run this before the tests
python -m pytest tests -q         # should report 330 passed
```

The scripts run in order, from `run_stage1.py` to `run_stage9.py`. From stage 6 on, each script does one job per run, for example `python run_stage6.py svm`; its first lines list the jobs. The results are already in `outputs/`, so you can read them without running anything.

`python reproduce.py` runs the whole project and compares the new results with the committed ones. It reuses the seven slowest jobs, which take several hours; `--full` runs those as well. On my laptop, two files of the null-shape check differ slightly from the committed ones, which were computed on a Linux server. The script ends by reporting those two.

## Data

The two raw exports of the ASPION L-Track loggers are in `data/`. They cover April to June 2026. The loggers rode in two cars that carried no food, and they stored an event when the acceleration crossed 2 g.

In the code and the file names, logger 1 is called `bottom` and logger 2 `top`. The words "on rack" and "suspended" come from the export names and have no meaning for the analysis.

## Project layout

```
data/               the raw logger exports
src/shockshape/     the package: parsing, features, labels, models, validation, controls, clustering
tests/              the pytest suite
run_stage1.py ...   one script per stage
reproduce.py        runs everything and checks the results
outputs/features/   feature tables and labels
outputs/results/    results of stages 5 to 9
outputs/figures/    figures
```

Some comments in the code mention notes in `docs/` and `outputs/notes/`. Those notes are not part of this repository.

## AI-assisted code

Claude Code (Anthropic) wrote and optimised most of the Python code and the tests. I reviewed the code, ran it and checked the results.

## Licence and citation

The code is under the MIT licence (see `LICENSE`). The files in `data/` are not covered by it. If you want to reuse the data, please contact me first, for example by opening an issue in this repository. To cite this project, use `CITATION.cff` or the "Cite this repository" button on GitHub.

## Thanks

I thank Elia Henrichs, who advised this project, and the Department of Food Informatics at the University of Hohenheim for the data.
