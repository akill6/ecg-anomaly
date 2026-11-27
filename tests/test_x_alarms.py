import importlib.util
from pathlib import Path

import numpy as np
from synth_table import synthetic_table
from test_stream import _ecg

from ecg_anomaly.data import EcgRecord
from ecg_anomaly.demo import analyze, annotate, fit_detector


def test_x_alarm_figure_runs():
    spec = importlib.util.spec_from_file_location(
        "plot_x", Path(__file__).parent.parent / "scripts" / "plot_x_alarms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t, d = synthetic_table(n_records=8, beats=300, seed=1)
    t["time_s"] = t.groupby("record").cumcount() * 0.8
    det = fit_detector(t, {k: 240.0 for k in d}, n_seeds=2, k=3, n_estimators=20, n_grid=20)
    x, beat_t = _ecg(seconds=120)
    keep = np.arange(len(beat_t)) % 5 != 0                    # every 5th beat unannotated -> X
    rec = EcgRecord("s", 250.0, x, "MLII", np.round(beat_t[keep] * 250).astype(int),
                    np.array(["N"] * int(keep.sum()), dtype=object))
    res = annotate(analyze(det, x, 250.0, thr=-1e9, record="s", chunk_s=60, overlap_s=15), rec)
    fig, n = mod.x_alarm_figure(res, rec, x, n=6)
    assert fig is not None and n >= 6
