import numpy as np
import pandas as pd

from ecg_anomaly.stream.af_report import af_operating_report, rpeak_times


def _windows():
    starts = np.arange(0, 600, 5.0)
    w = pd.DataFrame({"record": "r", "start": starts, "end": starts + 30})
    af = ((w.start + w.end) / 2 >= 200) & ((w.start + w.end) / 2 < 400)     # at least half of the window
    w["mad_rel"] = np.where(af, 0.3, 0.03) + np.random.default_rng(0).normal(0, 0.005, len(w))
    rh = pd.DataFrame({"start_s": [0.0, 200.0, 400.0], "end_s": [200.0, 400.0, 600.0],
                       "rhythm": ["(N", "(AFIB", "(N"]})
    return w, {"r": rh}


def test_operating_report_window_level_and_onset_delay():
    w, rh = _windows()
    s, roc, on = af_operating_report(w, rh, 0.1)
    assert s["auroc"] > 0.99 and s["sensitivity"] > 0.95 and s["specificity"] == 1.0
    assert s["sens_at_spec_95"] > 0.95 and s["spec_at_sens_95"] > 0.95
    assert len(on) == 1 and bool(on.found.iloc[0]) and s["onsets"] == 1
    assert abs(s["onset_delay_median_s"] - 15.0) < 1e-6          # first alarmed window is centred on the onset
    s2, _, on2 = af_operating_report(w, rh, 10.0)                # nothing alarms
    assert s2["sensitivity"] == 0.0 and not on2.found.iloc[0] and np.isnan(s2["onset_delay_median_s"])


def test_rpeak_times_chunked_matches_the_signal():
    from test_stream import _ecg
    x, beat_t = _ecg(seconds=180)
    t = rpeak_times(x, 250.0, "s", chunk_s=60, overlap_s=15)
    assert abs(len(t) - len(beat_t)) <= 3 and t.record.eq("s").all()
    assert (np.diff(t.time_s.to_numpy()) > 0).all()
