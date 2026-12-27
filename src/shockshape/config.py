from pathlib import Path
from dataclasses import dataclass

DATA = Path(__file__).parents[2] / "data"


@dataclass(frozen=True)
class Sensor:
    name: str
    path: Path
    n_events: int
    n_env_rows: int
    fs_expected: float


TOP = Sensor("top", DATA / "Top_suspended_2026-03-31_2026-06-30_English.xlsx",
             25, 8840, 100.0)
BOTTOM = Sensor("bottom", DATA / "Bottom_on_rack_2026-03-31_2026-06-30_English.xlsx",
                50, 8768, 200.0)
SENSORS = [TOP, BOTTOM]

SHEET = {"overview": 0, "measurements": 1, "shocks": 2,
         "details": 3, "inclination": 4, "alarms": 5}

ROW_LABELS = {
    "ms": {"Milliseconds", "Millisekunden"},
    "x":  {"X-axis (g)", "X-Achse (g)"},
    "y":  {"Y-axis (g)", "Y-Achse (g)"},
    "z":  {"Z-axis (g)", "Z-Achse (g)"},
}

N_SAMPLES = 40
LABEL_VECSUM = "Vector sum of all axes (g)"
LABEL_INTENSITY_MG = "Shock intensity (mg)"