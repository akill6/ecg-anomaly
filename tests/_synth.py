"""Shared helper for the app tests: a tiny synthetic detector set and an ECG file (no real data needed)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_anomaly.demo import fit_detector
from ecg_anomaly.demo.store import save_detector
from ecg_anomaly.stream.chunked import process_signal_chunked

ROOT = Path(__file__).resolve().parents[1]
FS = 250.0


def _check_all():
    spec = importlib.util.spec_from_file_location("check_all", ROOT / "scripts" / "check_all.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build_models(out: Path, transforms=("dct", "haar")) -> Path:
    ca = _check_all()
    parts, dur = [], {}
    for k in range(5):
        ect = list(np.arange(20.0 + 5 * k, 300.0, 41.0))
        tb, _ = process_signal_chunked(ca.make_ecg(300, seed=10 + k, ectopic=ect), FS, record=f"p{k}", keep_beats=False)
        near = np.abs(tb["time_s"].to_numpy()[:, None] - np.asarray(ect)[None, :]).min(axis=1)
        tb["cls"] = np.where(near < 0.15, "V", "N")
        parts.append(tb)
        dur[f"p{k}"] = 300.0
    train = pd.concat(parts, ignore_index=True)
    train["split"] = "train"
    for tf in transforms:
        save_detector(fit_detector(train, dur, tf), out / f"detector_{tf}.pkl", note="synthetic test")
    return out


def write_ecg(path: Path, seconds: float = 300.0) -> Path:
    ca = _check_all()
    x = ca.make_ecg(seconds, seed=2, ectopic=[60.0, 100.0, 140.0, 180.0, 220.0], noise=[(120, 130)], irregular=[(230, 280)])
    pd.DataFrame({"ecg": x}).to_csv(path, index=False)
    return path
