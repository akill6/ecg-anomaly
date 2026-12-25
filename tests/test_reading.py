"""Reading uploaded files: decimal comma, time columns, other sampling rates."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.signal import resample_poly

from ecg_anomaly.demo import analyze, plot_alarms
from ecg_anomaly.demo.io import parse_signal, time_columns, time_rate
from ecg_anomaly.demo.store import load_detector
from tests._synth import _check_all, build_models

WAVE = [np.sin(i / 3) for i in range(60)]


def csv(rows, header=None):
    return "\n".join(([header] if header else []) + rows).encode()


@pytest.mark.parametrize("header", [None, "ecg"])
def test_decimal_comma_in_one_column(header):
    t = parse_signal("a.csv", csv([f"{v:.3f}".replace(".", ",") for v in WAVE], header))
    assert t.shape == (60, 1) and t.iloc[:, 0].to_numpy() == pytest.approx(WAVE, abs=1e-3)
    assert not t.attrs["comma_ambiguous"]


def test_gaps_written_as_nan_in_a_decimal_comma_file():
    rows = [f"{1 + i % 8},{5 + i % 4}" for i in range(60)]
    rows[20:25] = ["nan"] * 5
    t = parse_signal("a.csv", csv(rows))
    assert t.shape == (60, 1) and int(t.iloc[:, 0].isna().sum()) == 5


def smooth(i, scale, offset):
    return offset + scale * np.sin(i / 25)


def test_two_integer_leads_without_header_are_recognised():
    t = parse_signal("a.csv", csv([f"{round(smooth(i, 200, 1000))},{round(smooth(i + 9, 150, 900))}"
                                   for i in range(600)]))
    assert t.shape == (600, 2) and t.attrs["comma"] == "separator" and not t.attrs["comma_ambiguous"]


@pytest.mark.parametrize("scale,offset", [(1.0, 1.5), (3.0, 5.0), (300.0, 512.0)])
def test_decimal_signal_without_leading_zeros_is_never_split(scale, offset):
    noise = np.random.default_rng(1).normal(0, scale / 200, 600)
    values = [smooth(i, scale, offset) + noise[i] for i in range(600)]
    rows = [f"{v:.3f}" for v in values if f"{v:.3f}".split(".")[1][0] != "0"]
    t = parse_signal("a.csv", csv([r.replace(".", ",") for r in rows]))
    assert t.attrs["comma"] != "separator"


def test_two_integer_columns_stay_two():
    t = parse_signal("a.csv", csv([f"{990 + i % 7},{1000 + i % 5}" for i in range(60)], "MLII,V5"))
    assert list(t.columns) == ["MLII", "V5"] and not t.attrs["comma_ambiguous"]


def test_unclear_comma_is_reported_and_can_be_settled():
    data = csv([f"{1 + i % 8},{5 + i % 4}" for i in range(60)])
    assert parse_signal("a.csv", data).attrs["comma_ambiguous"]
    assert parse_signal("a.csv", data, comma="decimal").shape == (60, 1)
    assert parse_signal("a.csv", data, comma="separator").shape == (60, 2)


@pytest.mark.parametrize("name,scale,rate", [("time", 1 / 360, 360.0), ("Time [s]", 1 / 500, 500.0),
                                             ("time_ms", 4.0, 250.0), ("sample", 1.0, None)])
def test_time_column_is_not_the_ecg(name, scale, rate):
    t = parse_signal("a.csv", csv([f"{i * scale:.6f},{v:.4f}" for i, v in enumerate(WAVE)], f"{name},ecg"))
    assert time_columns(t) == [name] and time_rate(t, name) == rate


def test_other_sampling_rates_are_brought_to_the_model_rate(tmp_path):
    det = load_detector(build_models(tmp_path, ("dct",)) / "detector_dct.pkl")
    x = _check_all().make_ecg(600, seed=2, ectopic=list(np.arange(30, 600, 40.0)))
    base = analyze(det, x, 250.0)
    f = Fraction(1000, 250)
    y = resample_poly(x, f.numerator, f.denominator)
    res = analyze(det, y, 1000.0)
    assert len(res.table) == len(base.table) and res.hours == pytest.approx(base.hours)
    assert abs(int(res.table.alarm.sum()) - int(base.table.alarm.sum())) <= 0.1 * base.table.alarm.sum() + 1
    assert np.abs(res.table["sample"] / 1000 - res.table["time_s"]).max() < 0.01
    assert plot_alarms(y, 1000.0, res, 20, 30) is not None


def test_irregular_rhythm_never_reaches_into_unreliable_signal(tmp_path):
    det = load_detector(build_models(tmp_path, ("dct",)) / "detector_dct.pkl")
    x = _check_all().make_ecg(600, seed=2, irregular=[(0, 600)])
    x[int(250 * 200):int(250 * 320)] = np.nan
    res = analyze(det, x, 250.0)
    assert res.skipped and len(res.af_episodes)
    for a, b in zip(res.af_episodes.start, res.af_episodes.end):
        assert all(b <= u or a >= v for u, v in res.skipped)
    assert res.af_episodes.duration.sum() <= res.analysed_s + 1e-6
