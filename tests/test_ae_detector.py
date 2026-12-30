"""The autoencoder detector: the NumPy copy matches PyTorch, the file round-trips, the DFT / DWT inputs are right."""
import numpy as np
import pandas as pd
import pytest

from ecg_anomaly.demo.ae import AEDetector, dft_real, load_ae, reconstruct, save_ae
from ecg_anomaly.features.spectral import dwt_coeffs


def _weights(seed=0, latent=4, length=175):
    rng = np.random.default_rng(seed)
    shapes = {"enc.0": (16, 3, 7), "enc.2": (32, 16, 5), "enc.4": (64, 32, 5), "to_latent": (latent, 64 * ((length + 7) // 8)),
              "from_latent": (64 * ((length + 7) // 8), latent), "dec.0": (64, 32, 4), "dec.2": (32, 16, 4),
              "dec.4": (16, 16, 4), "dec.6": (3, 16, 3)}
    out = {}
    for name, shape in shapes.items():
        out[name + ".weight"] = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        n = shape[1] if name in ("dec.0", "dec.2", "dec.4") else shape[0]
        out[name + ".bias"] = (rng.standard_normal(n) * 0.05).astype(np.float32)
    return out


def test_numpy_network_matches_pytorch():
    torch = pytest.importorskip("torch")
    from ecg_anomaly.deep.autoencoder import Conv1dAE
    torch.manual_seed(1)
    model = Conv1dAE(3, 175, 8).eval()
    x = np.random.default_rng(0).standard_normal((5, 3, 175)).astype(np.float32)
    with torch.no_grad():
        want = model(torch.as_tensor(x)).numpy()
    got = reconstruct({k: v.numpy() for k, v in model.state_dict().items()}, x)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("domain", ["signal", "dft", "haar", "db2"])
def test_saved_detector_round_trips(tmp_path, domain):
    sweep = pd.DataFrame({"thr": [1.0, 2.0], "false_episodes_per_hour": [20.0, 5.0]})
    weights = _weights(length=192 if domain in ("haar", "db2") else 175)
    loaded = load_ae(save_ae(AEDetector(weights, "raw", sweep, 100, domain), tmp_path / "d.npz"))
    assert loaded.transform == domain and loaded.n_beats == 100
    assert all(np.array_equal(loaded.weights[k], v) for k, v in weights.items())


def test_dft_and_dwt_keep_the_energy_of_a_beat():
    x = np.random.default_rng(0).standard_normal((4, 175))
    for coeffs in (dft_real(x), dwt_coeffs(x, "haar"), dwt_coeffs(x, "db2")):
        np.testing.assert_allclose((coeffs**2).sum(1), (x**2).sum(1))
    assert dft_real(x).shape == (4, 175) and dft_real(x[:, :174]).shape == (4, 174)
