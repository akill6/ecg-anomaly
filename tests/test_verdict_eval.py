import numpy as np
import pandas as pd

from ecg_anomaly.demo.verdict_eval import grid_search, metrics, predict, slice_result, truth_flags, unit_rows
from types import SimpleNamespace


def fake_res(hours=1.0):
    t = np.arange(0, hours * 3600, 0.8)
    tab = pd.DataFrame({"time_s": t, "noisy": False})
    ep = pd.DataFrame({"start": [100.0, 110.0, 1500.0], "end": [101.0, 111.0, 1501.0], "n_beats": [3, 3, 2],
                       "peak_score": [.7, .7, .6], "noisy_share": [0, 0, 0], "noisy": [False] * 3})
    af = pd.DataFrame({"start": [900.0], "end": [1000.0], "duration": [100.0]})
    return SimpleNamespace(hours=hours, table=tab, episodes=ep, af_episodes=af)


def test_slice_and_units():
    res = fake_res()
    s = slice_result(res, 600, 1200)
    assert len(s.episodes) == 0 and abs(s.af_episodes.duration.sum() - 100) < 1e-9 and abs(s.hours - 1 / 6) < 1e-9
    s2 = slice_result(res, 950, 1550)                       # clips the af interval to 50 s
    assert abs(s2.af_episodes.duration.sum() - 50) < 1e-9 and len(s2.episodes) == 1
    rows = unit_rows(res, np.array([]), np.array([]), None, "r")
    assert len(rows) == 6 and rows.loc[0, "top"] == 6 and rows.loc[1, "irreg"] > 0.15


def test_truth():
    t = np.array([10, 12, 14, 16, 18.0, 500])
    c = np.array(["V"] * 5 + ["N"])
    assert truth_flags(t, c, None, 0, 600)["truth_vf"]
    assert not truth_flags(t, c, None, 100, 600)["truth"]
    rh = pd.DataFrame({"start_s": [0.0, 200.0], "end_s": [200.0, 400.0], "rhythm": ["(N", "(AFIB"]})
    assert truth_flags(t, np.array(["N"] * 6), rh, 0, 600)["truth_rhythm"]
    assert not truth_flags(t, np.array(["N"] * 6), rh, 0, 220)["truth_rhythm"]   # only 20 s inside


def test_grid_separates():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.random(n) < 0.5
    rows = pd.DataFrame({"record": "r", "rate": np.where(y, 40, 5) + rng.normal(0, 2, n), "top": np.where(y, 8, 1),
                         "irreg": 0.0, "truth": y, "truth_vf": y, "truth_s": False, "truth_rhythm": False})
    g = grid_search(rows)
    assert g.balanced.iloc[0] > 0.95
    m = metrics(rows, predict(rows, 1e9, 10**9, 1.01))      # rule that never fires
    assert m["sens"] == 0 and m["spec"] == 1
