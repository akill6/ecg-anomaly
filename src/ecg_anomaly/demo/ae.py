"""The 1D-CNN autoencoder detector of the app: trained on normal beats, reconstruction error = score.

The network sees either the beat itself or its spectrum: DFT, or DWT (Haar, db2).

Training needs PyTorch (``scripts/build_ae_detector.py``). Running needs NumPy only: the few layers of
``deep.autoencoder.Conv1dAE`` are repeated here, and the detector file is a plain ``.npz`` of numbers
(it cannot run code when loaded).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..deep.data import beat_error, build_inputs
from ..features.spectral import dwt_coeffs

FORMAT = 1
SCORES = ("raw", "per-record")
DOMAINS = ("signal", "dft", "haar", "db2")
WINDOW = 300            # beats of the past used to put a patient's errors on a common scale


def dft_real(beats) -> np.ndarray:
    """Orthonormal DFT of every row as real numbers: DC, then (re, im) of each frequency."""
    n = beats.shape[1]
    c = np.fft.rfft(beats, axis=1, norm="ortho")
    pairs = np.sqrt(2.0) * np.stack([c.real, c.imag], axis=2)[:, 1 : (n + 1) // 2]
    parts = [c.real[:, :1], pairs.reshape(len(c), -1)]
    if n % 2 == 0:
        parts.append(c.real[:, -1:])              # the Nyquist frequency has no partner
    return np.concatenate(parts, axis=1)


def ae_inputs(table: pd.DataFrame, beats, domain: str = "signal") -> np.ndarray:
    """Network input: the z-scored beat (or its DFT / DWT coefficients) plus the two rhythm channels."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; choose from {DOMAINS}")
    x = build_inputs(table, beats, "rhythm")
    if domain == "signal":
        return x
    wave = dft_real(x[:, 0]) if domain == "dft" else dwt_coeffs(x[:, 0], domain)
    rhythm = np.repeat(x[:, 1:, :1], wave.shape[1], axis=2)      # constant channels, same length
    return np.concatenate([wave[:, None, :], rhythm], axis=1).astype(np.float32)


def _conv(x, w, b, stride: int, pad: int):
    """``torch.nn.Conv1d``: x (n, in, L), w (out, in, k)."""
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
    v = sliding_window_view(x, w.shape[2], axis=2)[:, :, ::stride]        # (n, in, L_out, k)
    out = np.tensordot(v, w, axes=([1, 3], [1, 2]))                        # (n, L_out, out)
    return out.transpose(0, 2, 1) + b[None, :, None]


def _deconv(x, w, b, stride: int = 2, pad: int = 1):
    """``torch.nn.ConvTranspose1d``: x (n, in, L), w (in, out, k)."""
    n, c, length = x.shape
    up = np.zeros((n, c, (length - 1) * stride + 1), x.dtype)
    up[:, :, ::stride] = x
    return _conv(up, w[:, :, ::-1].transpose(1, 0, 2), b, 1, w.shape[2] - 1 - pad)


def _relu(x):
    return np.maximum(x, 0.0)


def reconstruct(weights: dict, x, batch_size: int = 256) -> np.ndarray:
    """Forward pass of the autoencoder; ``weights`` is the ``state_dict`` as NumPy arrays."""
    w = weights
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    for i in range(0, len(x), batch_size):
        h = x[i : i + batch_size]
        for layer, stride, pad in (("enc.0", 2, 3), ("enc.2", 2, 2), ("enc.4", 2, 2)):
            h = _relu(_conv(h, w[layer + ".weight"], w[layer + ".bias"], stride, pad))
        shape = h.shape[1:]
        z = h.reshape(len(h), -1) @ w["to_latent.weight"].T + w["to_latent.bias"]
        h = (z @ w["from_latent.weight"].T + w["from_latent.bias"]).reshape(len(z), *shape)
        for layer in ("dec.0", "dec.2", "dec.4"):
            h = _relu(_deconv(h, w[layer + ".weight"], w[layer + ".bias"]))
        h = _conv(h, w["dec.6.weight"], w["dec.6.bias"], 1, 1)
        out[i : i + batch_size] = h[..., : x.shape[2]]
    return out


def calibrate_causal(error, records, window: int = WINDOW, min_periods: int = 30) -> np.ndarray:
    """error / median error of the previous ``window`` beats of the same recording (works on a stream)."""
    s = pd.Series(np.asarray(error, dtype=float))
    med = s.groupby(np.asarray(records), sort=False).transform(
        lambda r: r.rolling(window, min_periods=min(min_periods, len(r))).median().bfill())
    return (s / med.clip(lower=1e-12)).to_numpy()


@dataclass
class AEDetector:
    weights: dict
    score_type: str         # "raw" or "per-record"
    sweep: pd.DataFrame     # development beats: threshold -> false episodes per hour, sensitivity
    n_beats: int            # normal beats used for training
    transform: str = "signal"  # what the network sees: one of DOMAINS

    def score_beats(self, table: pd.DataFrame, beats) -> np.ndarray:
        x = ae_inputs(table, beats, self.transform)
        err = beat_error(x, reconstruct(self.weights, x))
        return calibrate_causal(err, table["record"].to_numpy()) if self.score_type == "per-record" else err


def save_ae(det: AEDetector, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": FORMAT, "score_type": det.score_type, "n_beats": det.n_beats,
            "transform": det.transform,
            "sweep_columns": list(det.sweep.columns)}
    np.savez_compressed(path, meta=json.dumps(meta), sweep=det.sweep.to_numpy(dtype=float),
                        **{"w:" + k: v for k, v in det.weights.items()})
    return path


def load_ae(path) -> AEDetector:
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: unknown detector file format {meta.get('format')}")
        weights = {k[2:]: f[k] for k in f.files if k.startswith("w:")}
        sweep = pd.DataFrame(f["sweep"], columns=meta["sweep_columns"])
    return AEDetector(weights, meta["score_type"], sweep, meta["n_beats"], meta.get("transform", "signal"))
