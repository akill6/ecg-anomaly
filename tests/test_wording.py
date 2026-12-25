"""How findings are described; the verdict itself does not depend on it."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ecg_anomaly.demo.plot import plot_overview
from ecg_anomaly.demo.summary import summarize


def result(alarm_every: int, irregular: bool = True, seconds: float = 600.0):
    t = np.arange(0, seconds, 0.8)
    alarm = np.zeros(len(t), bool)
    if alarm_every:
        alarm[::alarm_every] = True
    tab = pd.DataFrame({"time_s": t, "alarm": alarm, "noisy": False})
    ep = pd.DataFrame({"start": t[alarm], "end": t[alarm], "n_beats": 1, "peak_score": 0.7,
                       "noisy": False}) if alarm_every else pd.DataFrame(
        columns=["start", "end", "n_beats", "peak_score", "noisy"])
    af = pd.DataFrame([{"start": 0.0, "end": 500.0, "duration": 500.0}]) if irregular else None
    return SimpleNamespace(hours=seconds / 3600, analysed_s=seconds, table=tab, episodes=ep,
                           af_episodes=af, skipped=[], filled_s=0.0)


def test_long_cluster_is_given_as_a_rate():
    texts = [f.text for f in summarize(result(5, irregular=False)).findings]
    assert texts[0].startswith("Frequent atypical beats") and "per minute" in texts[0]


def test_irregular_rhythm_with_many_atypical_beats_says_so():
    s = summarize(result(5))
    assert any("are atypical. Check the ECG" in f.text for f in s.findings if f.kind == "irregular")
    assert any("Irregular rhythm" in r and "are atypical" in r for r in s.reasons)


def test_irregular_rhythm_alone_gets_no_explanation():
    s = summarize(result(0))
    assert s.level == "review" and not any("atypical" in f.text for f in s.findings)


def test_empty_overview_says_so():
    fig = plot_overview(result(0, irregular=False), 600.0)
    assert any(t.get_text() == "No alarm episodes" for t in fig.axes[0].texts)
    assert fig.axes[0].get_legend() is None
