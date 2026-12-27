import re
import numpy as np
import pandas as pd
import openpyxl
from shockshape.config import ROW_LABELS, N_SAMPLES, SHEET
from shockshape.io_excel import read_sheet

TIMESTAMP_PATTERN = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"


def find_block_starts(details):
    """Return row indices in the Shock Details sheet where an event block starts.

    Convention: anchors on the column-A timestamp, not the "Link" cell in column B, which pandas reads as empty.
    See docs/stage1_summary.md (correction 3).
    """
    col_a = details.iloc[:, 0].astype(str)
    is_timestamp = col_a.str.match(TIMESTAMP_PATTERN).fillna(False)
    return np.where(is_timestamp)[0]

def parse_block(details, start):
    """Parse the 7 rows starting at `start` into {"t": timestamp, "ms"/"x"/"y"/"z": float arrays of N_SAMPLES}.

    Convention: rows are matched by label against ROW_LABELS (English and German variants); non-numeric cells become NaN.
    """
    block = details.iloc[start:start + 7]
    event = {"t": pd.to_datetime(details.iloc[start, 0])}

    for _, row in block.iterrows():
        label = str(row.iloc[0]).strip()
        for key, variants in ROW_LABELS.items():
            if label in variants:
                values = pd.to_numeric(row.iloc[1:N_SAMPLES + 1], errors="coerce")
                event[key] = values.to_numpy(dtype=float)

    return event

def parse_sensor(sensor):
    """Parse every event in a sensor's Shock Details sheet into timestamps, (n_events, N_SAMPLES) x/y/z arrays, and fs.

    Convention: fs is derived from the first block's millisecond step (1000 / step), never hard-coded.
    Asserts that every block contains all four of ms, x, y, z. See docs/stage1_summary.md.
    """
    details = read_sheet(sensor, "details")
    starts = find_block_starts(details)
    events = [parse_block(details, s) for s in starts]

    for key in ("ms", "x", "y", "z"):
        missing = [i for i, e in enumerate(events) if key not in e]
        assert not missing, f"{sensor.name}: block(s) {missing} missing row '{key}'"

    ms = np.vstack([e["ms"] for e in events])
    step_ms = np.diff(ms[0])[0]
    fs = 1000.0 / step_ms

    return {
        "sensor": sensor.name,
        "t": np.array([e["t"] for e in events]),
        "x": np.vstack([e["x"] for e in events]),
        "y": np.vstack([e["y"] for e in events]),
        "z": np.vstack([e["z"] for e in events]),
        "fs": fs,
    }


def magnitude(events):
    """Return the per-sample vector magnitude sqrt(x**2 + y**2 + z**2) in g, shape (n_events, N_SAMPLES)."""
    return np.sqrt(events["x"]**2 + events["y"]**2 + events["z"]**2)

#magnitude

HYPERLINK_ROW = re.compile(r'#Shocks!A(\d+):J\d+')


def block_shocks_row_refs(sensor):
    """Return the Shocks-sheet row number embedded in each block's =HYPERLINK("#Shocks!A{n}:J{n}") formula, in block order.

    Convention: reads with data_only=False because the cached formula result is empty; serves as an exact second
    alignment check between Shock Details blocks and Shocks rows. See docs/stage1_summary.md (corrections 3-4).
    """
    wb = openpyxl.load_workbook(sensor.path, data_only=False)
    ws = wb.worksheets[SHEET["details"]]
    refs = []
    for row in range(1, ws.max_row + 1):
        value = ws.cell(row=row, column=2).value
        if isinstance(value, str) and value.startswith("=HYPERLINK("):
            match = HYPERLINK_ROW.search(value)
            refs.append(int(match.group(1)))
    return refs



