from pathlib import Path
import pandas as pd
from shockshape.config import SENSORS
from shockshape.features import load_waveforms, time_domain_features

frames = []
for sensor in SENSORS:
    events = load_waveforms(sensor)
    feats = time_domain_features(events)
    feats.insert(0, "sensor", sensor.name)
    frames.append(feats)
    print(f"{sensor.name}: {feats.shape[0]} events, {feats.shape[1] - 1} features")

all_features = pd.concat(frames, ignore_index=True)

Path("outputs/features").mkdir(parents=True, exist_ok=True)
all_features.to_csv("outputs/features/time_domain_features.csv", index=False)
print(f"saved pooled matrix: {all_features.shape}")