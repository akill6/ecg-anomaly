import numpy as np
import pandas as pd
import pytest

from ecg_anomaly.stream import (
    alarm_episodes, chunk_bounds, episode_metrics, episode_sweep, process_signal_chunked,
    threshold_for_episode_rate, true_episodes,
)
from ecg_anomaly.stream.episodes import threshold_grid


def _table():
    # one record, one beat per second for 100 s; a run of V at 20-24 s, single S at 60 s
    t = np.arange(100.0)
    cls = np.array(["N"] * 100, dtype=object)
    cls[20:25] = "V"
    cls[60] = "S"
    return pd.DataFrame({"record": "r1", "time_s": t, "cls": cls}), {"r1": 100.0}


def test_alarm_and_true_episodes_merge_close_beats():
    ep = alarm_episodes([0, 1, 2, 10, 11, 30], [1, 1, 1, 1, 1, 1], gap_s=3)
    assert list(ep.n_beats) == [3, 2, 1] and list(ep.start) == [0, 10, 30]
    tab, _ = _table()
    te = true_episodes(tab.time_s, tab.cls, gap_s=3)
    assert list(te.n_beats) == [5, 1] and te.V.tolist() == [True, False] and te.S.tolist() == [False, True]


def test_episode_metrics_perfect_and_partial_detector():
    tab, dur = _table()
    perfect = np.where(np.isin(tab.cls, ["S", "V"]), 1.0, 0.0)
    m = episode_metrics(tab, perfect, 0.5, dur)
    assert m["sens_episode"] == 1 and m["false_episodes_per_hour"] == 0
    assert m["sens_episode_V"] == 1 and m["sens_episode_S"] == 1 and m["alarm_beats_per_hour"] == 6 * 36
    # only the LAST beat of the run alarms -> detected, latency = 4 s; the S episode is missed
    late = np.zeros(100)
    late[24] = 1
    m = episode_metrics(tab, late, 0.5, dur)
    assert m["sens_episode"] == 0.5 and m["latency_run_median_s"] == 4 and m["runs_detected"] == 1
    assert m["sens_episode_S"] == 0


def test_false_alarms_are_merged_and_beat_rate_is_larger():
    tab, dur = _table()
    s = np.zeros(100)
    s[40:48] = 1                      # 8 consecutive false beats = ONE false episode
    s[80] = 1                         # + one isolated
    m = episode_metrics(tab, s, 0.5, dur)
    assert m["false_episodes_per_hour"] == pytest.approx(2 * 36) and m["false_beats_per_hour"] == pytest.approx(9 * 36)
    # an alarm next to a true beat (within tol) is part of that anomaly, not a false alarm
    s = np.zeros(100)
    s[26] = 1
    assert episode_metrics(tab, s, 0.5, dur, tol_s=2.0)["false_episodes_per_hour"] == 0
    assert episode_metrics(tab, s, 0.5, dur, tol_s=0.5)["false_episodes_per_hour"] == 36


def test_paced_beats_are_ignored_and_x_counts_as_false():
    tab, dur = _table()
    tab.loc[10, "cls"], tab.loc[11, "cls"] = "Q", "X"
    s = np.zeros(100)
    s[10] = s[11] = 1
    m = episode_metrics(tab, s, 0.5, dur)
    assert m["false_beats_per_hour"] == 36       # only X


def test_sweep_and_threshold_choice():
    rng = np.random.default_rng(0)
    tab, dur = _table()
    tab = pd.concat([tab.assign(record=f"r{i}", time_s=tab.time_s) for i in range(6)], ignore_index=True)
    dur = {f"r{i}": 100.0 for i in range(6)}
    score = rng.normal(0, 1, len(tab)) + 3 * np.isin(tab.cls, ["S", "V"])
    sw = episode_sweep(tab, score, dur, threshold_grid(tab, score, 40))
    assert (sw.alarm_beats_per_hour.diff().dropna() >= 0).all()      # descending thresholds
    row = threshold_for_episode_rate(sw, 20)
    assert row.false_episodes_per_hour <= 20
    admissible = sw[sw.false_episodes_per_hour <= 20]
    assert row.thr == admissible.thr.min() and row.sens_episode == admissible.sens_episode.max()
    assert row.sens_episode > 0.5


def test_chunk_bounds_cover_signal_exactly():
    b = list(chunk_bounds(1050, 10.0, chunk_s=30, overlap_s=5))
    assert b[0][:2] == (0, 300) and b[-1][1] == 1050
    assert all(x[1] == y[0] for x, y in zip(b, b[1:]))
    assert all(lo <= a and e <= hi for a, e, lo, hi in b)
    with pytest.raises(ValueError):
        list(chunk_bounds(10, 1.0, chunk_s=0))


def _ecg(seconds=150, fs=250.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = np.zeros(n)
    t = np.arange(n) / fs
    beat_t, cur = [], 0.6
    while cur < seconds - 0.6:
        beat_t.append(cur)
        cur += 0.8 + 0.05 * np.sin(cur / 7) + rng.normal(0, 0.01)
    for bt in beat_t:
        x += 1.0 * np.exp(-((t - bt) ** 2) / (2 * 0.012 ** 2))
        x += 0.25 * np.exp(-((t - bt - 0.25) ** 2) / (2 * 0.04 ** 2))
        x -= 0.12 * np.exp(-((t - bt + 0.18) ** 2) / (2 * 0.02 ** 2)) * -1
    return x + 0.4 * np.sin(2 * np.pi * 0.2 * t) + rng.normal(0, 0.02, n), np.array(beat_t)


def test_chunked_processing_matches_whole_record():
    x, _ = _ecg()
    whole, _ = process_signal_chunked(x, 250.0, chunk_s=1e6, overlap_s=0)   # one chunk
    chunk, bz = process_signal_chunked(x, 250.0, chunk_s=40, overlap_s=15)
    assert bz.shape[0] == len(chunk) and chunk["sample"].is_unique
    # same beats (within 2 samples), no beat lost or invented at the chunk borders
    a, b = whole["sample"].to_numpy(), chunk["sample"].to_numpy()
    assert abs(len(a) - len(b)) <= 1
    match = np.abs(a[:, None] - b[None, :]).min(axis=1) <= 2
    assert match.mean() > 0.99
    # RR-based features agree away from the very first / last beats
    j = [int(np.argmin(np.abs(b - s))) for s in a]
    for col in ("rr_prev", "rr_next"):
        d = np.abs(whole[col].to_numpy()[2:-2] - chunk[col].to_numpy()[j][2:-2])
        assert np.median(d) < 1e-6 and d.max() < 0.05


def test_evaluate_stream_smoke():
    from synth_table import synthetic_table

    from ecg_anomaly.stream.evaluate import evaluate_stream
    dev, dd = synthetic_table(n_records=8, beats=120, seed=1)
    ev, de = synthetic_table(n_records=5, beats=120, seed=2)
    for t, s in ((dev, 0.8), (ev, 0.8)):
        t["time_s"] = t.groupby("record").cumcount() * s
    summ, curves, recs = evaluate_stream(dev, dd, {"syn": (ev, de)}, targets=(5, 20), n_estimators=20,
                                         n_grid=20, log=lambda *_: None)
    assert set(summ.norm) == {"offline", "causal"} and len(summ) == 4
    met = summ[summ.target_met]
    assert len(met) and (met.false_episodes_per_hour <= met.target_per_h + 1e-9).all()
    assert len(recs) == 2 * ev.record.nunique() and {"sens_beat", "thr"} <= set(curves.columns)
    assert summ.sens_episode.between(0, 1).all()


def test_threshold_methods():
    from ecg_anomaly.stream.thresholds import burnin_z, record_rank
    t = pd.DataFrame({"record": ["a"] * 100 + ["b"] * 100, "time_s": list(range(100)) * 2})
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(0, 1, 100), rng.normal(50, 10, 100)]     # record b: another scale
    z = burnin_z(t, s, burn_s=50)
    assert abs(np.median(z[:100])) < 0.3 and abs(np.median(z[100:])) < 0.3
    assert np.percentile(z[100:], 75) - np.percentile(z[100:], 25) == pytest.approx(
        np.percentile(z[:100], 75) - np.percentile(z[:100], 25), rel=0.6)
    r = record_rank(t, s)
    assert r[:100].max() == 1.0 and r[100:].max() == 1.0 and len(np.unique(r[:100])) == 100
    # the most anomalous score of each record has rank 1
    assert r[:100].argmax() == s[:100].argmax() and r[100:].argmax() == s[100:].argmax()


def test_evaluate_thresholds_smoke():
    from synth_table import synthetic_table

    from ecg_anomaly.stream.thresholds import evaluate_thresholds
    dev, dd = synthetic_table(n_records=8, beats=300, seed=1)
    ev, de = synthetic_table(n_records=5, beats=300, seed=2)
    for t in (dev, ev):
        t["time_s"] = t.groupby("record").cumcount() * 0.8
    dd = {k: 300 * 0.8 for k in dd}
    de = {k: 300 * 0.8 for k in de}
    summ, curves, recs = evaluate_thresholds(dev, dd, {"syn": (ev, de)}, burn_min=1, targets=(10, 40),
                                             n_estimators=20, n_grid=20, log=lambda *_: None)
    assert set(summ.method) == {"raw", "burnin", "rank"} and len(summ) == 6
    assert summ.transfer_sens_episode.between(0, 1).all() and summ.records_over_3x.between(0, 1).all()
    assert set(recs.method) == {"raw", "burnin", "rank"}


def test_label_free_folds_and_oof_scores():
    from ecg_anomaly.stream.calibration import label_free_folds, oof_scores
    f = label_free_folds(["b", "a", "c", "d", "e", "f"], k=3)
    assert sorted(f.values()) == [0, 0, 1, 1, 2, 2] and f["a"] == 0 and f["b"] == 1
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    rec = np.repeat([f"r{i}" for i in range(6)], 100)
    s = oof_scores(X, rec, seeds=(0,), k=3, n_estimators=20)
    assert np.isfinite(s).all() and len(s) == 600


def test_evaluate_calibration_smoke():
    from synth_table import synthetic_table

    from ecg_anomaly.stream.calibration import evaluate_calibration
    dev, dd = synthetic_table(n_records=8, beats=300, seed=1)
    ev, de = synthetic_table(n_records=5, beats=300, seed=2)
    for t in (dev, ev):
        t["time_s"] = t.groupby("record").cumcount() * 0.8
    dd = {k: 240.0 for k in dd}
    de = {k: 240.0 for k in de}
    out = evaluate_calibration(dev, dd, {"syn": (ev, de)}, n_seeds=2, k=3, targets=(10, 40),
                               n_estimators=20, n_grid=20, log=lambda *_: None)
    assert len(out) == 2 * 2 * 2 and set(out.threshold_from) == {"in-sample", "out-of-fold"}
    assert out.transfer_sens_episode.between(0, 1).all()


def test_beat_quality_flags_noisy_and_flat_stretches():
    from ecg_anomaly.stream.quality import beat_quality
    x, beat_t = _ecg(seconds=150)
    rng = np.random.default_rng(3)
    x = x.copy()
    x[int(50 * 250):int(70 * 250)] += rng.normal(0, 0.3, int(20 * 250))     # muscle noise 50-70 s
    x[int(100 * 250):int(112 * 250)] = 0.0                                 # lead off 100-112 s
    samples = np.round(beat_t * 250).astype(int)
    q = beat_quality(x, 250.0, samples)
    t = samples / 250
    clean = (t > 10) & (t < 40)
    noisy = (t > 53) & (t < 68)
    flat = (t > 103) & (t < 110)
    assert q.noise_ratio[clean].median() < 1.5 < 4 < q.noise_ratio[noisy].median()
    assert q.bad[flat].all() and not q.bad[clean].any()


def test_gating_suppresses_alarms_and_selects_on_dev():
    from synth_table import synthetic_table

    from ecg_anomaly.stream.gating import GATES, attach_quality, evaluate_gates, gate_mask
    dev, dd = synthetic_table(n_records=8, beats=300, seed=1)
    ev, de = synthetic_table(n_records=5, beats=300, seed=2)
    for t in (dev, ev):
        t["time_s"] = t.groupby("record").cumcount() * 0.8
        t["sample"] = (t["time_s"] * 250).astype(int)
    dd = {k: 240.0 for k in dd}
    de = {k: 240.0 for k in de}

    def quality(t, seed):
        rng = np.random.default_rng(seed)
        return pd.DataFrame({"record": t.record, "sample": t["sample"],
                             "noise_ratio": rng.gamma(2, 0.6, len(t)),
                             "p2p_ratio": rng.gamma(2, 0.6, len(t)),
                             "bad": rng.random(len(t)) < 0.05})
    q = {"dev": quality(dev, 0), "syn": quality(ev, 1)}
    t = attach_quality(ev, q["syn"])
    assert len(t) == len(ev) and gate_mask(t, GATES["none"]).sum() == 0
    assert gate_mask(t, GATES["noise > 5"]).mean() < gate_mask(t, GATES["noise > 2"]).mean()
    out = evaluate_gates(dev, dd, {"syn": (ev, de)}, q, n_seeds=2, k=3, targets=(10, 40),
                         n_estimators=20, n_grid=20, log=lambda *_: None)
    assert set(out.gate) == set(GATES) and out.selected_on_dev.groupby(out.gate).first().sum() == 1
    none = out[(out.gate == "none") & (out.target_per_h == 10)].iloc[0]
    assert none.beats_gated == 0
    gated = out[(out.gate == "noise > 2") & (out.target_per_h == 10)].iloc[0]
    assert gated.beats_gated > 0.05 and out.transfer_sens_episode.between(0, 1).all()


def test_rhythm_intervals_and_classification():
    from ecg_anomaly.stream.rhythm import (
        classify_alarm_episodes, rhythm_coverage, rhythm_intervals,
    )
    iv = rhythm_intervals([100 * 250, 200 * 250], ["(AFIB\x00", "(N"], 250.0, 300 * 250)
    assert list(iv.rhythm) == ["(N", "(AFIB", "(N"] and list(iv.start_s) == [0, 100, 200]
    assert list(iv.end_s) == [100, 200, 300]
    t = np.arange(300.0)
    cls = np.array(["N"] * 300, dtype=object)
    cls[30] = "V"                                       # a real anomalous beat
    tab = pd.DataFrame({"record": "r", "time_s": t, "cls": cls})
    score = np.zeros(300)
    score[[30, 120, 121, 122, 250]] = 1.0               # beat anomaly, AF alarm run, a false alarm
    ep = classify_alarm_episodes(tab, score, 0.5, {"r": iv})
    assert list(ep.category) == ["beat anomaly", "abnormal rhythm", "false"]
    assert ep.n_beats.tolist() == [1, 3, 1] and ep.rhythm.tolist() == ["", "(AFIB", ""]
    cov = rhythm_coverage(tab, score, 0.5, {"r": iv}, min_len_s=10)
    assert len(cov) == 1 and cov.rhythm.iloc[0] == "(AFIB" and cov.beats.iloc[0] == 100
    assert cov.alarm_share.iloc[0] == pytest.approx(0.03) and cov.alarm_share_normal_rhythm.iloc[0] == pytest.approx(0.01)
    assert classify_alarm_episodes(tab, score, 0.5, {}).category.tolist() == ["beat anomaly", "false", "false"]
