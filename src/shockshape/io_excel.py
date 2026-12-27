import pandas as pd
from shockshape.config import SHEET


def read_sheet(sensor, key, header=None):
    return pd.read_excel(sensor.path, sheet_name=SHEET[key], header=header)