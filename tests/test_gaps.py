"""Missing samples and flat lines: no alarms there, nothing is dropped silently, time does not move."""
import numpy as np
import pytest

from ecg_anomaly.demo import analyze, plot_alarms, plot_overview, summarize
from ecg_anomaly.demo.io import parse_signal
from ecg_anomaly.demo.report import build_report_pdf
from ecg_anomaly.demo.store import load_detector
from ecg_anomaly.demo.verdict_eval import slice_result
from ecg_anomaly.stream.gaps import fill_gaps, plan, unreliable
from tests._synth import _check_all, build_models

FS = 250.0


@pytest.fixture(scope="module")
def det(tmp_path_factory):
    d = build_models(tmp_path_factory.mktemp("gaps"), ("dct",))
    return load_detector(d / "detector_dct.pkl")


def ecg():
    return _check_all().make_ecg(1500, seed=2, ectopic=list(np.arange(30, 1500, 40.0)))


def test_clean_signal_is_untouched():
    x = ecg()
    assert np.array_equal(fill_gaps(x), x)
    assert not unreliable(x, FS).any()
    assert plan(unreliable(x, FS), FS) == ([(0, len(x))], [], 0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_single_bad_sample_loses_nothing(det, bad):
    x = ecg()
    clean = analyze(det, x, FS)
    y = x.copy()
    y[100_000] = bad
    res = analyze(det, y, FS)
    assert len(res.table) == len(clean.table) and res.skipped == []
    assert "filled by interpolation" in " ".join(summarize(res).reasons)


def test_long_dropout_is_reported_and_has_no_alarms(det):
    x = ecg()
    x[int(600 * FS):int(720 * FS)] = np.nan
    res = analyze(det, x, FS)
    s = summarize(res)
    assert res.skipped == [(598.0, 722.0)] and res.analysed_s == pytest.approx(1376)
    t = res.table["time_s"]
    assert not ((t >= 600) & (t < 720)).any() and t.max() > 1490          # time axis kept
    assert not ((res.episodes.start < 720) & (res.episodes.end >= 600)).any()
    assert s.reasons[0].startswith("Analysed 22:56 of 25:00") and "9:58 to 12:02" in s.reasons[0]
    assert not any("quality is good" in r for r in s.reasons)   # never claimed
    assert slice_result(res, 600.0, 1200.0).analysed_s == pytest.approx(478)
    for fig in (plot_alarms(x, FS, res, 590, 30), plot_overview(res, 1500)):
        assert fig is not None
    assert build_report_pdf(res, x, FS, s).startswith(b"%PDF")


@pytest.mark.parametrize("signal", [np.full(int(60 * FS), np.nan), np.zeros(int(60 * FS))])
def test_nothing_to_analyse_is_not_a_clean_result(det, signal):
    res = analyze(det, signal, FS)
    s = summarize(res)
    assert s.level == "insufficient"
    assert build_report_pdf(res, signal, FS, s).startswith(b"%PDF")


def test_csv_keeps_the_position_of_missing_values():
    text = "ecg\n" + "".join("NaN\n" if 10 <= i < 14 else "\n" if i == 20 else f"{i}\n" for i in range(100))
    col = parse_signal("a.csv", text.encode())["ecg"]
    assert len(col) == 100 and col.isna().sum() == 5 and col[99] == 99


@pytest.mark.parametrize("value", [np.nan, 0.0, 5.0])      # missing, lead off, saturation
def test_short_holes_raise_no_alarms(det, value):
    x = _check_all().make_ecg(1500, seed=2)
    clean = analyze(det, x, FS).table
    starts = np.arange(60.3, 1440, 47.17)
    length = 0.5 if np.isnan(value) else 1.5              # a flat line counts from 1 s on
    y = x.copy()
    for s in starts:
        y[int(s * FS):int((s + length) * FS)] = value
    res = analyze(det, y, FS)

    def near(tab):
        t = tab.time_s.to_numpy()
        m = np.any([(t > s - 4) & (t < s + length + 5) for s in starts], axis=0)
        return int(tab.alarm.to_numpy()[m].sum())

    assert len(res.skipped) == len(starts)
    assert near(res.table) <= near(clean) + 1
