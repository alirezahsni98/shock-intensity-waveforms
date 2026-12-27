from pathlib import Path
import numpy as np
from shockshape.config import SENSORS
from shockshape.parse import parse_sensor

Path("outputs/waveforms").mkdir(parents=True, exist_ok=True)

for sensor in SENSORS:
    events = parse_sensor(sensor)
    np.savez(f"outputs/waveforms/{sensor.name}.npz",
             t=events["t"].astype("datetime64[s]"),
             x=events["x"], y=events["y"], z=events["z"],
             fs=events["fs"])
    print(f"saved {sensor.name}: {events['x'].shape} at {events['fs']:.0f} Hz")