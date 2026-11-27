import numpy as np
import pandas as pd

from ecg_anomaly.stream.diagnose import diagnose


def test_false_alarm_breakdown():
    n = 100
    t = np.arange(n) * 1.0
    cls = np.array(["N"] * n, dtype=object)
    cls[50] = "V"
    cls[10] = "X"
    score = np.zeros(n)
    score[[10, 30, 52, 70, 71]] = 1.0                 # X; isolated N; N next to V; a run of 2 N
    tab = pd.DataFrame({"record": "r1", "time_s": t, "cls": cls, "score": score})
    z = pd.DataFrame({"a": np.where(score > 0, 5.0, 0.1), "b": 0.1})
    d = diagnose(tab, 0.5, {"r1": 100.0}, z=z, gap_s=3.0, near=5).iloc[0]
    assert d.false_beats == 5 and d.share_X == 0.2
    assert d.share_near_anomaly == 0.2                # beat 52 near the V at 50
    assert d.share_isolated == 0.6                    # beats 10, 30 and 52 stand alone; 70 and 71 form a run
    assert d.top_features.startswith("a")


def test_noisy_report_counts_false_and_true_episodes():
    from ecg_anomaly.stream.diagnose import noisy_report
    t = np.arange(200) * 1.0
    cls = np.array(["N"] * 200, dtype=object)
    cls[100] = "V"
    score = np.zeros(200)
    score[[20, 21]] = 1.0       # false episode in noise
    score[[60]] = 1.0           # false episode, clean
    score[[100]] = 1.0          # true episode, clean
    noisy = np.zeros(200, dtype=bool)
    noisy[18:24] = True
    tab = pd.DataFrame({"record": "r", "time_s": t, "cls": cls, "score": score, "noisy": noisy})
    r = noisy_report(tab, 0.5, {"r": 200.0})
    assert (r["false_episodes"], r["false_noisy"], r["true_episodes"], r["true_noisy"]) == (2, 1, 1, 0)
    assert r["false_per_hour_without_noisy"] == r["false_per_hour"] / 2


def test_s_beat_report_ranks_features_and_models():
    from ecg_anomaly.stream.diagnose import s_beat_report
    rng = np.random.default_rng(0)
    n = 600
    cls = np.array(["N"] * n, dtype=object)
    cls[:60] = "S"
    cls[60:90] = "V"
    x = pd.DataFrame({"good": rng.normal(0, 1, n) + 3 * (cls == "S"), "noise": rng.normal(0, 1, n)})
    rec = np.where(np.arange(n) % 2 == 0, "a", "b")
    r = s_beat_report(x, cls, rec, x["noise"].to_numpy(), x["good"].to_numpy())
    assert r["features"].feature.iloc[0] == "good" and r["features"].auroc_S.iloc[0] > 0.9
    m = r["models"].set_index("model")
    assert m.loc["supervised", "auroc_S"] > 0.9 > m.loc["unsupervised", "auroc_S"]
    assert r["records"].s_beats.sum() == 60
