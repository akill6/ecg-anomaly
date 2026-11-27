import numpy as np
import pandas as pd
import pytest
from synth_table import synthetic_table
from synthetic_ecg import irregular_ecg
from test_stream import _ecg

from ecg_anomaly.demo import fit_detector
from ecg_anomaly.stream.fresh import pool_af, pool_beats, process_record


@pytest.fixture(scope="module")
def det():
    t, d = synthetic_table(n_records=8, beats=300, seed=1)
    t["time_s"] = t.groupby("record").cumcount() * 0.8
    return fit_detector(t, {k: 300 * 0.8 for k in d}, n_seeds=2, k=3, n_estimators=20, n_grid=20)


def test_beats_are_pooled_over_records(det):
    x, beat_t = _ecg(seconds=120)
    sym = np.array(["N"] * len(beat_t), dtype=object)
    sym[40:44] = "V"
    beats = {"ann_samples": np.round(beat_t * 250).astype(int), "ann_symbols": sym}
    rs = [process_record(det, x, 250.0, n, -1e9, beats, None) for n in ("a", "b")]
    per, pooled = pool_beats(rs, -1e9)
    assert len(per) == 2 and pooled["episodes"] == 2 and pooled["sens_episode"] == 1.0
    assert pool_beats([process_record(det, x, 250.0, "c", 0.0, None, None)], 0.0)[0].empty


def test_af_is_pooled_and_scored_against_rhythms(det):
    x, a, b = irregular_ecg()
    rh = pd.DataFrame({"start_s": [0.0, a, b], "end_s": [a, b, len(x) / 250.0],
                       "rhythm": ["(N", "(AFIB", "(N"]})
    r = process_record(det, x, 250.0, "syn", 1e9, None, rh)
    per, pooled = pool_af([r])
    assert len(per) == 1 and pooled["af_windows"] > 0 and pooled["normal_windows"] > 0
    assert pooled["af_intervals"] == 1 and pooled["auroc"] > 0.9
    assert pool_af([process_record(det, x, 250.0, "n", 1e9, None, None)])[0].empty
