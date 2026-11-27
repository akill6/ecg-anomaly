import numpy as np
from synth_table import synthetic_table

from ecg_anomaly.features import ALL_FEATURES
from ecg_anomaly.models import BaselineScorer
from ecg_anomaly.stream.supervised import evaluate_supervised


def test_supervised_and_unsupervised_are_compared_side_by_side():
    t, d = synthetic_table(n_records=14, beats=300, seed=2)
    t["time_s"] = t.groupby("record").cumcount() * 0.8
    dur = {k: 300 * 0.8 for k in d}
    z = t.groupby("record")[ALL_FEATURES].transform(lambda c: (c - c.median()) / c.std())
    t[ALL_FEATURES] = z                                   # each patient has its own "normal"
    dev, ev = t[t.split != "test"].reset_index(drop=True), t[t.split == "test"].reset_index(drop=True)
    xd, xe = dev[ALL_FEATURES].to_numpy(), ev[ALL_FEATURES].to_numpy()
    m = BaselineScorer("iforest", seed=0, n_estimators=50).fit(xd)
    res = evaluate_supervised(xd, dev, dur, {"syn": (ev, xe, dur)}, m.score(xd), {"syn": m.score(xe)},
                              targets=(30,), k=3, n_grid=30)
    a = res.set_index("method")
    assert len(res) == 4 and set(res.threshold) == {"development", "matched"}
    a = res[res.threshold == "matched"].set_index("method")
    assert (a["auroc_beat"] > 0.55).all()        # only V is shifted in the synthetic data
    assert {"sens_episode", "sens_episode_V", "false_episodes_per_hour"} <= set(res.columns)
