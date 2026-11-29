import matplotlib
import numpy as np
import pandas as pd
import pytest
from synth_table import synthetic_table
from test_stream import _ecg

matplotlib.use("Agg")
from ecg_anomaly.demo import Summary, VerdictRule, analyze, fit_detector, summarize
from ecg_anomaly.demo.core import Analysis
from ecg_anomaly.demo.report import build_report_pdf
from ecg_anomaly.demo.store import load_detector, save_detector
from ecg_anomaly.demo.summary import clock, clusters, heart_rate


def _analysis(episodes, af=None, hours=1.0, noisy=0.0, n=3000):
    ep = pd.DataFrame(episodes, columns=["start", "end", "n_beats", "peak_score", "noisy"])
    ep["duration"] = ep["end"] - ep["start"]
    ep["noisy_share"] = ep["noisy"].astype(float)
    table = pd.DataFrame({"time_s": np.arange(n) * 1.2, "noisy": np.arange(n) < noisy * n})
    afd = pd.DataFrame(af or [], columns=["start", "end"])
    afd["duration"] = afd["end"] - afd["start"]
    return Analysis(table, ep, 0.5, 10.0, hours, None, afd)


def test_clock():
    assert clock(59.6) == "1:00" and clock(125) == "2:05" and clock(3725) == "1:02:05"


def test_clusters_merge_close_episodes():
    ep = pd.DataFrame({"start": [10, 20, 200], "end": [12, 25, 201], "n_beats": [2, 3, 1],
                       "peak_score": [.6, .7, .65]})
    c = clusters(ep, 30)
    assert len(c) == 2 and c[0]["beats"] == 5 and c[0]["end"] == 25 and c[0]["peak"] == .7


def test_quiet_recording_has_no_findings():
    s = summarize(_analysis([[100, 100, 1, .6, False], [900, 901, 2, .6, False]]))
    assert s.level == "none" and s.findings == [] and "No clusters" in s.reasons[0]


def test_cluster_and_irregular_trigger_review_and_interleave():
    eps = [[100, 130, 8, .8, False], [400, 420, 6, .7, False], [1000, 1010, 5, .9, False]]
    s = summarize(_analysis(eps, af=[[2000, 2300]]))
    assert s.level == "review"
    assert [f.kind for f in s.findings] == ["atypical", "irregular", "atypical", "atypical"]
    assert s.findings[0].beats == 8 and [f.n for f in s.findings] == [1, 2, 3, 4]
    assert any("Irregular" in r for r in s.reasons) or any("Clusters" in r for r in s.reasons)


def test_four_beats_is_below_the_cluster_threshold():
    s = summarize(_analysis([[100, 110, 4, .9, False]]))
    assert s.level == "none" and s.findings == []


def test_noisy_alarms_are_not_findings_but_noise_is_reported():
    eps = [[100, 130, 20, .9, True]]
    s = summarize(_analysis(eps, noisy=0.3))
    assert s.findings == [] and s.level == "none"
    assert any("Noisy signal" in r for r in s.reasons)


def test_high_rate_is_a_note_not_a_verdict():
    eps = [[i * 100.0, i * 100.0, 1, .6, False] for i in range(30)]        # scattered single alarms, no cluster
    s = summarize(_analysis(eps, hours=1.0))
    assert s.level == "none" and any(r.startswith("Note:") and "alarm episodes" in r for r in s.reasons)


def test_high_rate_can_decide_if_asked():
    eps = [[i * 100.0, i * 100.0, 1, .6, False] for i in range(30)]
    s = summarize(_analysis(eps, hours=1.0), VerdictRule(rate_decides=True))
    assert s.level == "review" and "Many alarm episodes" in s.reasons[0]


def test_heart_rate():
    t = pd.DataFrame({"time_s": np.arange(60) * 0.8})
    h = heart_rate(t)
    assert h["hr_median"] == pytest.approx(75) and np.isnan(heart_rate(t.head(5))["hr_median"])


@pytest.fixture(scope="module")
def det_and_res():
    t, d = synthetic_table(n_records=8, beats=300, seed=1)
    t["time_s"] = t.groupby("record").cumcount() * 0.8
    det = fit_detector(t, {k: 240.0 for k in d}, n_seeds=2, k=3, n_estimators=20, n_grid=20)
    x, _ = _ecg(seconds=120)
    return det, x, analyze(det, x, 250.0, thr=-1e9, chunk_s=60, overlap_s=15)


def test_summary_on_real_analysis_and_pdf(det_and_res):
    det, x, res = det_and_res
    s = summarize(res)
    assert isinstance(s, Summary) and s.stats["beats"] == len(res.table)
    pdf = build_report_pdf(res, x, 250.0, s, "synthetic", {1: "confirmed"})
    assert pdf[:5] == b"%PDF-" and len(pdf) > 5000


def test_detector_roundtrip(det_and_res, tmp_path):
    det, x, res = det_and_res
    p = save_detector(det, tmp_path / "d.pkl")
    det2 = load_detector(p)
    r2 = analyze(det2, x, 250.0, thr=-1e9, chunk_s=60, overlap_s=15)
    assert np.allclose(r2.table.score, res.table.score)


def test_detector_version_mismatch(det_and_res, tmp_path, monkeypatch):
    det, _, _ = det_and_res
    p = save_detector(det, tmp_path / "d.pkl")
    import sklearn
    monkeypatch.setattr(sklearn, "__version__", "0.0.1")
    with pytest.raises(ValueError, match="rebuild"):
        load_detector(p)
