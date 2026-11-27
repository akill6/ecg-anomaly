import matplotlib
import numpy as np
import pytest
from synth_table import synthetic_table
from test_stream import _ecg

matplotlib.use("Agg")
from ecg_anomaly.demo import analyze, fit_detector, plot_alarms, threshold_for


@pytest.fixture(scope="module")
def dev():
    t, d = synthetic_table(n_records=8, beats=300, seed=1)
    t["time_s"] = t.groupby("record").cumcount() * 0.8
    return t, {k: 300 * 0.8 for k in d}


@pytest.mark.parametrize("transform", ["dct", "dft", "haar", "db2"])
def test_every_transform_can_be_fitted_and_used(dev, transform):
    det = fit_detector(*dev, transform=transform, n_seeds=2, k=3, n_estimators=20, n_grid=20)
    assert det.features.endswith("" if transform == "dct" else transform)
    x, _ = _ecg(seconds=120)
    res = analyze(det, x, 250.0, target_per_hour=30, chunk_s=60, overlap_s=15)
    assert {"score", "alarm", "time_s"} <= set(res.table.columns) and len(res.table) > 100
    assert res.episodes.n_beats.sum() == res.table.alarm.sum()
    assert (res.episodes.duration >= 0).all() and res.hours == pytest.approx(120 / 3600)


def test_stricter_target_gives_higher_threshold(dev):
    det = fit_detector(*dev, n_seeds=2, k=3, n_estimators=20, n_grid=30)
    assert threshold_for(det, 2) >= threshold_for(det, 60)
    x, _ = _ecg(seconds=100)
    a = analyze(det, x, 250.0, thr=-1e9, chunk_s=50, overlap_s=10)     # everything alarms
    b = analyze(det, x, 250.0, thr=1e9, chunk_s=50, overlap_s=10)      # nothing alarms
    assert a.table.alarm.all() and len(a.episodes) >= 1 and len(b.episodes) == 0


def test_plot_runs(dev):
    det = fit_detector(*dev, n_seeds=2, k=3, n_estimators=20, n_grid=20)
    x, _ = _ecg(seconds=60)
    res = analyze(det, x, 250.0, thr=-1e9, chunk_s=30, overlap_s=10)
    fig = plot_alarms(x, 250.0, res, start_s=5, width_s=20,
                      ann_samples=np.array([2000, 3000]), ann_symbols=np.array(["N", "V"]))
    assert fig.axes[0].get_xlim()[0] >= 4.9


def test_annotated_evaluation(dev):
    from ecg_anomaly.data import EcgRecord
    det = fit_detector(*dev, n_seeds=2, k=3, n_estimators=20, n_grid=20)
    x, beat_t = _ecg(seconds=120)
    sym = np.array(["N"] * len(beat_t), dtype=object)
    sym[40:44] = "V"                                     # a run of 4 ventricular beats
    rec = EcgRecord("syn", 250.0, x, "MLII", np.round(beat_t * 250).astype(int), sym)
    from ecg_anomaly.demo import annotate, evaluate_annotated
    res = annotate(analyze(det, x, 250.0, thr=-1e9, record="syn", chunk_s=60, overlap_s=15), rec)
    assert (res.table.cls == "V").sum() >= 3 and set(res.table.cls) <= {"N", "V", "X"}
    m = evaluate_annotated(res, 120.0)
    assert m["episodes"] == 1 and m["sens_episode"] == 1.0          # alarm on everything
    res2 = annotate(analyze(det, x, 250.0, thr=1e9, record="syn", chunk_s=60, overlap_s=15), rec)
    m2 = evaluate_annotated(res2, 120.0)
    assert m2["sens_episode"] == 0.0 and m2["false_episodes_per_hour"] == 0


def test_detector_ensemble_and_threshold_source(dev):
    a = fit_detector(*dev, n_seeds=3, oof=True, k=3, n_estimators=20, n_grid=20)
    b = fit_detector(*dev, n_seeds=3, oof=False, n_estimators=20, n_grid=20)
    assert len(a.models) == 3 and len(b.models) == 3
    assert threshold_for(a, 30) != threshold_for(b, 30)       # out-of-fold scores differ


def test_irregular_rhythm_episode_is_reported(dev):
    from synthetic_ecg import irregular_ecg
    det = fit_detector(*dev, n_seeds=2, k=3, n_estimators=20, n_grid=20)
    x, af_from, af_to = irregular_ecg()
    res = analyze(det, x, 250.0, target_per_hour=30, chunk_s=60, overlap_s=15)
    assert res.af_episodes is not None and len(res.af_episodes) >= 1
    e = res.af_episodes.iloc[0]
    assert e.start < af_to and e.end > af_from            # overlaps the irregular stretch
    assert res.af_episodes.duration.sum() < 0.8 * len(x) / 250    # not the whole recording
    fig = plot_alarms(x, 250.0, res, start_s=af_from, width_s=30)
    assert fig is not None


def test_alarms_in_noise_are_flagged_not_removed(dev):
    det = fit_detector(*dev, n_seeds=2, k=3, n_estimators=20, n_grid=20)
    x, _ = _ecg(seconds=120)
    rng = np.random.default_rng(0)
    x = x.copy()
    x[250 * 50: 250 * 70] += rng.normal(0, 0.8, 250 * 20)      # 20 s of muscle-like noise
    res = analyze(det, x, 250.0, thr=-1e9, chunk_s=60, overlap_s=15)
    assert res.table.alarm.all() and {"noisy", "noisy_share"} <= set(res.table) | set(res.episodes)
    t = res.table
    assert t.noisy[(t.time_s > 52) & (t.time_s < 68)].mean() > 0.8
    assert t.noisy[(t.time_s < 40) | (t.time_s > 80)].mean() < 0.1
    assert (res.episodes.n_beats.sum() == t.alarm.sum())       # nothing was removed
