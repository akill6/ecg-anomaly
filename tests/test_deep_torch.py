"""Tests that need PyTorch (skipped when it is not installed)."""

import numpy as np
import pytest
from synth_table import synthetic_table
from test_deep import _beats

from ecg_anomaly.deep.data import beat_error  # noqa: E402

torch = pytest.importorskip("torch")
from ecg_anomaly.deep.autoencoder import (  # noqa: E402
    Conv1dAE, encode, fit_autoencoder, load_model, per_beat_loss, reconstruct,
    save_model, score_autoencoder,
)


@pytest.mark.parametrize("length", [175, 100, 64])
@pytest.mark.parametrize("channels", [1, 3])
def test_autoencoder_keeps_input_shape(length, channels):
    m = Conv1dAE(channels, length, latent=8, base=8)
    x = torch.randn(4, channels, length)
    assert m(x).shape == x.shape and m.encode(x).shape == (4, 8)


def test_per_beat_loss_matches_numpy_error():
    x, r = torch.randn(6, 3, 20), torch.randn(6, 3, 20)
    assert np.allclose(per_beat_loss(x, r, 0.7).numpy(), beat_error(x.numpy(), r.numpy(), 0.7), atol=1e-6)


def _train(seed=0, epochs=12):
    rng = np.random.default_rng(seed)
    cls = np.where(rng.random(1200) < 0.1, "V", "N")
    x = _beats(cls, 64, seed)[:, None, :]
    return cls, x, fit_autoencoder(x[:900], x[900:], latent=6, base=8, epochs=epochs,
                                   batch_size=128, seed=seed, device="cpu")


def test_autoencoder_learns_normal_beats_and_ranks_anomalies_higher():
    cls, x, (model, hist) = _train()
    assert hist["val"][-1] < 0.5 * hist["val"][0] or min(hist["val"]) < 0.05
    s = score_autoencoder(model, x)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(cls == "V", s) > 0.9
    assert reconstruct(model, x[:5]).shape == x[:5].shape and encode(model, x[:5]).shape == (5, 6)


def test_training_is_reproducible_and_model_roundtrips(tmp_path):
    cls, x, (m1, _) = _train(seed=3, epochs=3)
    _, _, (m2, _) = _train(seed=3, epochs=3)
    assert np.allclose(score_autoencoder(m1, x[:50]), score_autoencoder(m2, x[:50]), atol=1e-5)
    save_model(m1, tmp_path / "m.pt")
    m3 = load_model(tmp_path / "m.pt", device="cpu")
    assert np.allclose(score_autoencoder(m1, x[:50]), score_autoencoder(m3, x[:50]), atol=1e-5)


def test_cross_validate_deep_smoke():
    from ecg_anomaly.deep.evaluate import cross_validate_deep, summarize_deep
    tab, dur = synthetic_table(n_records=9, beats=120, seed=2)
    tab["split"] = "train"
    beats = _beats(tab.cls, 64)
    folds, scores, extras = cross_validate_deep(
        tab, beats, dur, k=3, latent=4, base=4, epochs=2, batch_size=64, device="cpu",
        n_estimators=20, log=lambda *_: None)
    assert {"hand", "pca-shape", "ae-shape", "pca-rhythm", "ae-rhythm", "fusion"} == set(folds.model)
    assert len(folds) == 18 and len(scores) == 6 * len(tab)
    assert set(scores.model) == set(folds.model) and np.isfinite(scores.score).all()
    summ = summarize_deep(folds)
    assert "auprc_se" in summ and len(summ) == 6 and set(extras["example"]) == {"shape", "rhythm"}


def test_noise_and_init_model_options_and_improved_cv_smoke():
    from ecg_anomaly.deep.improve import cross_validate_improved
    cls, x, (m, _) = _train(seed=1, epochs=2)
    m2, h2 = fit_autoencoder(x[:900], x[900:], latent=6, base=8, epochs=2, batch_size=128, seed=1,
                             device="cpu", noise=0.1, init_model=m, lr=3e-4)
    assert len(h2["val"]) >= 1
    tab, dur = synthetic_table(n_records=9, beats=120, seed=2)
    tab["split"] = "train"
    folds, scores = cross_validate_improved(
        tab, _beats(tab.cls, 64), dur, k=3, latent=4, base=4, epochs=2, finetune_epochs=1,
        batch_size=64, device="cpu", n_estimators=20, log=lambda *_: None)
    expected = {"hand", "ae", "ae+cal", "ae-latent", "hand+ae-latent", "ae-robust",
                "ae-robust+cal", "ae-robust-latent", "hand+ae-robust-latent"}
    assert set(folds.model) == expected and len(folds) == 27
    assert np.isfinite(scores.score).all()


def test_final_comparison_smoke():
    from ecg_anomaly.deep.final import evaluate_final_ae
    dev, dd = synthetic_table(n_records=8, beats=100, seed=3)
    ev, de = synthetic_table(n_records=6, beats=100, seed=4)
    ev["record"] = "e" + ev["record"]
    de = {"e" + k: v for k, v in de.items()}
    res, scores, hist = evaluate_final_ae(
        dev, _beats(dev.cls, 64), {"set": (ev, _beats(ev.cls, 64), de)}, latent=4, base=4,
        epochs=2, batch_size=64, device="cpu", n_boot=20, n_estimators=20, log=lambda *_: None)
    assert list(res.model) == ["hand", "hand+ae"] and len(scores) == 2
    r = res[res.model == "hand+ae"].iloc[0]
    for k in ("sens@30", "sens@100", "sensS@100", "auprc", "auroc"):
        assert np.isfinite(r[f"d_{k}"]) and r[f"d_{k}_lo"] <= r[f"d_{k}_hi"]


def test_more_data_fold_smoke():
    from ecg_anomaly.deep.more_data import prepare, run_fold
    t, d = synthetic_table(n_records=9, beats=80, seed=3)
    e, _ = synthetic_table(n_records=4, beats=80, seed=4)
    e["record"] = "x" + e["record"]
    ctx = prepare(t, _beats(t.cls, 64), d, e, _beats(e.cls, 64), k=3, per_record=20)
    rows, score_rows = run_fold(ctx, 0, seeds=2, latent=4, base=4, epochs=2, batch_size=64,
                                device="cpu", n_estimators=20, log=lambda *_: None)
    names = {r["model"] for r in rows}
    assert {"hand", "hand+extra", "ae[ds1/s1]", "ae[extra/s2]", "hand+ae[extra/s2]"} <= names
    assert len(names) == 10 and all(np.isfinite(r["auprc"]) for r in rows)
    assert all(len(s) == (ctx["fold_of"] == 0).sum() for s in score_rows)
