"""The "check the signal" hint: where it appears, and that it changes nothing else."""
import numpy as np
from scipy.signal import butter, filtfilt

from ecg_anomaly.demo import analyze, core, summarize
from ecg_anomaly.stream.noise_warning import stretches_to_check
from tests._synth import _check_all, build_models
from ecg_anomaly.demo.store import load_detector

FS = 250.0


def noise(n, seed=0):
    b, a = butter(3, [0.5, 40], btype="band", fs=FS)
    return filtfilt(b, a, np.random.default_rng(seed).standard_normal(n))


def rows(flags, start=0):
    return [((start + i) * 10.0, f) for i, f in enumerate(flags)]


def test_share_must_exceed_thirty_percent():
    assert stretches_to_check(rows([True] * 18 + [False] * 42), 600.0) == []
    assert stretches_to_check(rows([True] * 19 + [False] * 41), 600.0) == [(0.0, 600.0)]


def test_short_stretches_are_not_judged_and_neighbours_join():
    assert stretches_to_check(rows([True] * 29), 290.0) == []
    assert stretches_to_check(rows([True] * 30), 300.0) == [(0.0, 300.0)]
    assert stretches_to_check(rows([True] * 120), 1200.0) == [(0.0, 1200.0)]


def test_in_the_analysis(tmp_path, monkeypatch):
    det = load_detector(build_models(tmp_path) / "detector_dct.pkl")
    clean = _check_all().make_ecg(1200, seed=3)
    noisy = clean.copy()
    a, b = int(600 * FS), int(1200 * FS)
    noisy[a:b] = noise(b - a) * clean.std()

    res = analyze(det, clean, FS)
    assert res.check_signal == []
    assert "Check the signal" not in " ".join(summarize(res).reasons)

    with_hint = analyze(det, noisy, FS)
    assert with_hint.check_signal == [(600.0, 1200.0)]
    text = " ".join(summarize(with_hint).reasons)
    assert "10:00 to 20:00" in text and "quality is good" not in text

    monkeypatch.setattr(core, "stretches_to_check", lambda windows, total_s: [])
    without = analyze(det, noisy, FS)                       # same results with the hint off
    assert without.table.equals(with_hint.table) and without.episodes.equals(with_hint.episodes)
    assert without.af_episodes.equals(with_hint.af_episodes)
    assert summarize(without).level == summarize(with_hint).level
