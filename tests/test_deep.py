import numpy as np
import pandas as pd
import pytest
from synth_table import synthetic_table

from ecg_anomaly.deep import PCAScorer, build_inputs
from ecg_anomaly.deep.data import beat_error, rhythm_channels, split_records


def _beats(cls, length=64, seed=0):
    """Narrow pulses for N / S, wide inverted pulses for V (a clearly different shape)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-1, 1, length)
    out = np.empty((len(cls), length), np.float32)
    for i, c in enumerate(cls):
        w, a = (0.45, -1.2) if c == "V" else (0.12, 1.0)
        out[i] = a * np.exp(-((t - rng.normal(0, 0.02)) / w) ** 2) + 0.03 * rng.normal(size=length)
    return out


def _table(n=300, seed=0):
    rng = np.random.default_rng(seed)
    cls = np.where(rng.random(n) < 0.1, "V", "N")
    return pd.DataFrame({"record": ["a"] * (n // 2) + ["b"] * (n - n // 2), "cls": cls,
                         "ratio_prev": rng.normal(1, 0.05, n), "ratio_next": rng.normal(1, 0.05, n)})


# ---------------------------------------------------------------- numpy-only parts
def test_build_inputs_shapes_and_rhythm_channels():
    tab = _table(50)
    tab.loc[0, ["ratio_prev", "ratio_next"]] = [0.5, 5.0]
    tab.loc[1, "ratio_prev"] = np.nan
    tab.loc[2, "ratio_next"] = -1.0  # invalid -> 0
    b = _beats(tab.cls, 64)
    assert build_inputs(tab, b, "shape").shape == (50, 1, 64)
    x = build_inputs(tab, b, "rhythm")
    assert x.shape == (50, 3, 64) and x.dtype == np.float32
    assert np.allclose(x[:, 0], b)
    assert np.allclose(x[0, 1], np.log(0.5)) and np.allclose(x[0, 2], 1.0)  # log 5 clipped to 1
    assert np.all(x[1, 1] == 0) and np.all(x[2, 2] == 0)
    assert np.all(x[3, 1] == x[3, 1, 0])  # constant channel
    with pytest.raises(ValueError):
        build_inputs(tab, b[:-1])
    with pytest.raises(ValueError):
        build_inputs(tab, b, "bogus")
    assert rhythm_channels(tab).shape == (50, 2)


def test_beat_error_weights_rhythm_channels():
    x = np.zeros((2, 3, 10))
    r = x.copy()
    r[:, 0] = 1.0   # waveform error 1
    r[:, 1:] = 2.0  # rhythm error 4
    assert np.allclose(beat_error(x, r, rr_weight=0.0), 1.0)
    assert np.allclose(beat_error(x, r, rr_weight=0.5), 3.0)
    assert np.allclose(beat_error(x[:, :1], r[:, :1]), 1.0)  # shape-only input


def test_split_records_is_patient_wise_and_reproducible():
    recs = np.repeat([f"r{i}" for i in range(20)], 5)
    tr, va = split_records(recs, 0.15, seed=1)
    assert not set(tr) & set(va) and len(va) == 3 and len(tr) == 17
    assert (tr, va) == split_records(recs, 0.15, seed=1)


def test_pca_scorer_flags_beats_outside_the_subspace():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(3, 40))
    x = (rng.normal(size=(500, 3)) @ basis)[:, None, :]
    pca = PCAScorer(3).fit(x)
    odd = rng.normal(size=(5, 1, 40)) * 3
    assert pca.score(x).max() < 1e-12 and pca.score(odd).min() > 0.5
    assert pca.reconstruct(x).shape == x.shape


def test_calibration_trim_and_latent_helpers():
    from ecg_anomaly.deep import calibrate_by_record_median, normalized_latent, trim_mask
    rng = np.random.default_rng(0)
    rec = np.repeat(["a", "b"], 200)
    s = np.concatenate([rng.gamma(2, 1, 200), 50 * rng.gamma(2, 1, 200)])  # very different scales
    c = calibrate_by_record_median(s, rec)
    assert np.allclose([np.median(c[:200]), np.median(c[200:])], 1.0)
    keep = trim_mask(s, rec, 0.1)
    assert abs(keep[:200].mean() - 0.9) < 0.02 and abs(keep[200:].mean() - 0.9) < 0.02
    assert s[:200][~keep[:200]].min() >= np.quantile(s[:200], 0.89)  # the largest ones are dropped
    z = normalized_latent(rng.normal(5, 2, (400, 4)) * np.repeat([[1], [10]], 200, axis=0), rec)
    assert z.shape == (400, 4) and abs(np.median(z.iloc[:200, 0])) < 1e-9
    assert abs(np.median(z.iloc[200:, 1])) < 1e-9


def test_paired_sens_bootstrap_detects_a_better_scorer():
    from ecg_anomaly.evaluation.metrics import paired_sens_bootstrap
    rng = np.random.default_rng(0)
    n = 3000
    cls = np.where(rng.random(n) < 0.1, "V", "N")
    rec = np.repeat([f"r{i}" for i in range(10)], n // 10)
    good = rng.normal(0, 1, n) + 3.0 * (cls == "V")   # separates V well
    poor = rng.normal(0, 1, n) + 0.5 * (cls == "V")
    df = pd.DataFrame({"record": rec, "cls": cls, "a": poor, "b": good})
    dur = {r: 3600.0 for r in set(rec)}
    out = paired_sens_bootstrap(df, "a", "b", dur, targets=(30,), n_boot=50)
    assert out["d_sens@30"] > 0.2 and out["d_sens@30_lo"] > 0 and out["p_better_sens@30"] == 1.0


def test_subsample_per_record_caps_each_record():
    from ecg_anomaly.deep.more_data import subsample_per_record
    t, _ = synthetic_table(n_records=5, beats=100, seed=1)
    pos = subsample_per_record(t, 30, seed=0)
    assert (t.iloc[pos].groupby("record").size() == 30).all() and (np.diff(pos) > 0).all()
    assert np.array_equal(pos, subsample_per_record(t, 30, seed=0))
    assert len(subsample_per_record(t, 1000)) == len(t)


def test_prepare_more_data_shapes():
    from ecg_anomaly.deep.more_data import prepare
    t, d = synthetic_table(n_records=8, beats=80, seed=2)
    e, _ = synthetic_table(n_records=4, beats=80, seed=5)
    e["record"] = "x" + e["record"]
    ctx = prepare(t, _beats(t.cls, 64), d, e, _beats(e.cls, 64), k=3, per_record=20)
    assert len(ctx["ex"]) == 80 and ctx["ex_x"].shape[0] == 80 and ctx["x"].shape[0] == len(t)
    assert set(ctx["fold_of"]) == {0, 1, 2} and len(ctx["hand"]) == len(t)
