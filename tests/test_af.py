import numpy as np
import pandas as pd
import pytest

from ecg_anomaly.stream.af import (
    FEATURES, rr_windows, sample_entropy, window_features, window_labels,
)
from ecg_anomaly.stream.af_eval import (
    af_interval_sensitivity, alarm_episodes_af, evaluate_af, threshold_for_false_rate,
)
from ecg_anomaly.stream.rhythm import rhythm_intervals


def _beats(seconds, af_from=None, af_to=None, seed=0):
    """Beat times: regular 75/min, irregularly irregular inside [af_from, af_to)."""
    rng = np.random.default_rng(seed)
    t, out = 0.5, []
    while t < seconds:
        out.append(t)
        in_af = af_from is not None and af_from <= t < af_to
        t += rng.uniform(0.4, 1.2) if in_af else 0.8 + 0.01 * rng.normal()
    return np.array(out)


def test_irregularity_features_separate_af_from_regular():
    rng = np.random.default_rng(0)
    reg, af = 0.8 + 0.01 * rng.normal(size=40), rng.uniform(0.4, 1.2, 40)
    a, b = window_features(reg), window_features(af)
    assert b["cv"] > 5 * a["cv"] and b["rmssd_rel"] > 5 * a["rmssd_rel"] and b["pnn_rel"] > 0.5 > a["pnn_rel"]
    assert sample_entropy(np.sin(np.arange(40) / 3)) < sample_entropy(rng.uniform(size=40))
    assert set(FEATURES) <= set(a)


def _data(seed=0, with_af=True):
    rows, durs, rh = [], {}, {}
    for i in range(6):
        rec = f"r{i}"
        af = (150, 400) if (with_af and i % 2 == 0) else (None, None)
        t = _beats(600, *af, seed=seed + i)
        rows.append(pd.DataFrame({"record": rec, "time_s": t}))
        durs[rec] = 600.0
        rh[rec] = rhythm_intervals([af[0] * 250, af[1] * 250] if af[0] else [], ["(AFIB", "(N"] if af[0] else [],
                                   250.0, 600 * 250)
    tab = pd.concat(rows, ignore_index=True)
    return rr_windows(tab, durs), rh, durs


def test_windows_labels_and_detection():
    w, rh, du = _data()
    assert {"record", "start", "end", "n_beats", *FEATURES} <= set(w.columns) and len(w) > 600
    lab = window_labels(w, rh)
    assert lab.frac_af.max() == pytest.approx(1.0) and lab.frac_af[w.record == "r1"].sum() == 0
    res = evaluate_af((w, rh, du), {"other": _data(seed=50)}, target_per_hour=5, seeds=(0,),
                      k=3, n_estimators=30)
    row = res[(res.dataset == "other") & (res.method == "iforest")].iloc[0]
    assert row.auroc > 0.95 and row.af_interval_sens == 1.0 and row.af_intervals == 3
    assert row.false_per_hour <= 40
    cv = res[(res.dataset == "other") & (res.method == "cv")].iloc[0]
    assert cv.auroc > 0.95


def test_alarm_episode_classification_and_threshold():
    w, rh, du = _data()
    score = w["cv"].to_numpy()
    ep = alarm_episodes_af(w, score, 0.1, rh)
    assert set(ep.category) <= {"AF / flutter", "other rhythm", "false"}
    assert (ep[ep.record == "r1"].category == "false").all() or ep[ep.record == "r1"].empty
    det, tot = af_interval_sensitivity(w, score, 0.1, rh)
    assert (det, tot) == (3, 3)
    thr = threshold_for_false_rate(w, score, rh, du, target_per_hour=1.0)
    ep = alarm_episodes_af(w, score, thr, rh)
    assert (ep.category == "false").sum() / (6 * 600 / 3600) <= 1.0
