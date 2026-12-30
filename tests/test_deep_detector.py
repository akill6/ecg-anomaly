"""The research mode: NumPy running must match the PyTorch training code, and the app's analysis
must give the same scores as the pipeline used in the experiment."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ecg_anomaly.deep.autoencoder import Conv1dAE  # noqa: E402
from ecg_anomaly.demo import analyze  # noqa: E402
from ecg_anomaly.demo.deep import (  # noqa: E402
    CENTRE, DeepDetector, _centre_error, _feature_error, expected_beats, load_deep, save_deep,
)
from ecg_anomaly.features import FEATURE_SETS  # noqa: E402


def as_numpy(net):
    return {k: v.detach().numpy() for k, v in net.state_dict().items()}


def small_detector():
    torch.manual_seed(0)
    wide, masked = Conv1dAE(3, 300, 16), Conv1dAE(3, 300, 8)
    n = len(FEATURE_SETS["all"])
    feats = torch.nn.Sequential(torch.nn.Linear(n, 20), torch.nn.GELU(), torch.nn.Linear(20, 6),
                                torch.nn.Linear(6, 20), torch.nn.GELU(), torch.nn.Linear(20, n))
    sweep = pd.DataFrame({"thr": [0.5], "false_episodes_per_hour": [1.0]})
    return (DeepDetector(as_numpy(wide), as_numpy(masked), as_numpy(feats), sweep, 10),
            wide, masked, feats)


def signal(seconds=120, fs=250.0):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.02, int(seconds * fs))
    k = np.arange(-25, 26)
    for p in range(200, len(x) - 200, 205):
        x[p + k] += np.exp(-(k / 6.0) ** 2)
    return x


def test_numpy_matches_torch():
    det, wide, masked, feats = small_detector()
    x = np.random.default_rng(1).normal(size=(5, 3, 300)).astype(np.float32)
    hidden = x.copy()
    hidden[:, 0, CENTRE] = 0
    with torch.no_grad():
        for net, weights, inp, flag in ((wide, det.wide, x, False), (masked, det.masked, hidden, True)):
            want = ((net(torch.from_numpy(inp))[:, 0, CENTRE] - torch.from_numpy(x)[:, 0, CENTRE]) ** 2)
            np.testing.assert_allclose(_centre_error(weights, x, flag), want.mean(1).numpy(), rtol=1e-3)
        f = np.random.default_rng(2).normal(size=(7, len(FEATURE_SETS["all"]))).astype(np.float32)
        want = ((feats(torch.from_numpy(f)) - torch.from_numpy(f)) ** 2).mean(1)
        np.testing.assert_allclose(_feature_error(det.features, f), want.numpy(), rtol=1e-4)


def test_save_load_analyze_and_picture(tmp_path):
    det = small_detector()[0]
    back = load_deep(save_deep(det, tmp_path / "d.npz"))
    x = signal()
    a, b = analyze(det, x, 250.0), analyze(back, x, 250.0)
    assert len(a.table) > 100 and np.isfinite(a.table["score"]).all()
    np.testing.assert_allclose(a.table["score"], b.table["score"])
    t, y, curves = expected_beats(back, x, 250.0, a.table, 10.0, 10.0)
    assert len(t) == len(y) == 2500 and len(curves) >= 10
    assert all(np.isfinite(c).all() for _, c in curves)
    t2 = expected_beats(back, x[::1], 500.0, a.table, 5.0, 10.0)[0]
    assert len(t2) == 2500
