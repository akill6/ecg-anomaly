"""Research mode of the app: autoencoders trained on healthy people only (phase28, chosen on DS1).

score = log(wide) + 0.5 log(masked) + 0.5 log(features), where

* wide:     error of the central beat, the network sees 2.4 s around it;
* masked:   the central beat is hidden from the network and restored from its neighbours;
* features: error of a small autoencoder of the 29 beat and rhythm features.

Running needs NumPy only; the detector file is a plain ``.npz`` of numbers. Training and export:
``scripts/build_deep_detector.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.special import erf

from ..deep.data import rhythm_channels
from ..features import FEATURE_SETS
from ..preprocessing import preprocess
from ..stream.gaps import fill_gaps
from .ae import calibrate_causal, reconstruct

FORMAT = 1
MODEL_FS = 250.0
HALF = 300                          # samples at 250 Hz on each side of the R peak: 1.2 s
LENGTH = HALF                       # window length after keeping every second sample
CENTRE = slice(150 - 31, 150 + 56)  # 0.25 s before to 0.45 s after the R peak, at 125 Hz
W_MASKED, W_FEATURES = 0.5, 0.5     # chosen on DS1
NETS = ("wide", "masked", "features")


def cut(signal, samples):
    """2.4 s around every R peak at 125 Hz (z-scored), and the mean and deviation removed."""
    y = np.pad(signal, HALF, mode="edge")
    idx = np.asarray(samples, dtype=int)[:, None] + np.arange(0, 2 * HALF, 2)[None, :]
    w = y[idx].astype(np.float32)
    mean = w.mean(1, keepdims=True)
    w -= mean
    std = np.maximum(w.std(1, keepdims=True), 1e-6)
    return w / std, mean, std


def net_input(table: pd.DataFrame, waves) -> np.ndarray:
    """(n, 3, 300): the window and the two rhythm ratios as constant channels."""
    ratios = np.repeat(rhythm_channels(table, 1.0)[:, :, None], LENGTH, axis=2)
    return np.concatenate([waves[:, None, :], ratios], axis=1)


def _hide(x):
    x = x.copy()
    x[:, 0, CENTRE] = 0.0
    return x


def _centre_error(weights, x, masked: bool) -> np.ndarray:
    out = np.empty(len(x))
    for i in range(0, len(x), 1024):
        b = x[i : i + 1024]
        r = reconstruct(weights, _hide(b) if masked else b)
        out[i : i + 1024] = ((r[:, 0, CENTRE] - b[:, 0, CENTRE]) ** 2).mean(1)
    return out


def feature_matrix(normed: pd.DataFrame) -> np.ndarray:
    x = normed[FEATURE_SETS["all"]].to_numpy(float)
    return np.clip(np.nan_to_num(x), -10, 10).astype(np.float32)


def _feature_error(w, x) -> np.ndarray:
    def linear(h, k):
        return h @ w[f"{k}.weight"].T + w[f"{k}.bias"]

    def gelu(h):
        return 0.5 * h * (1.0 + erf(h / np.sqrt(2.0)))

    r = linear(gelu(linear(linear(gelu(linear(x, 0)), 2), 3)), 5)
    return ((x - r) ** 2).mean(1)


@dataclass
class DeepDetector:
    wide: dict              # weights (state_dict as NumPy arrays)
    masked: dict
    features: dict
    sweep: pd.DataFrame     # development beats: threshold -> false episodes per hour, sensitivity
    n_beats: int            # healthy beats used for training
    transform: str = "deep"

    def score(self, table: pd.DataFrame, normed: pd.DataFrame, waves) -> np.ndarray:
        """``waves``: z-scored windows of ``cut`` for the beats of ``table``."""
        x = net_input(table, waves)
        rec = table["record"].to_numpy()
        wide = calibrate_causal(_centre_error(self.wide, x, False), rec)
        masked = calibrate_causal(_centre_error(self.masked, x, True), rec)
        feats = _feature_error(self.features, feature_matrix(normed))
        return (np.log(wide + 1e-9) + W_MASKED * np.log(masked + 1e-9)
                + W_FEATURES * np.log(feats + 1e-9))


def expected_beats(det: DeepDetector, signal, fs: float, table: pd.DataFrame, start_s: float,
                   width_s: float):
    """For the picture: the filtered ECG of a window and, for every beat in it, what the masked
    network expects there when it sees only the neighbours. Returns ``(t, y, [(t_i, y_i), ...])``."""
    pad = 5.0
    lo, hi = max(start_s - pad, 0.0), min(start_s + width_s + pad, len(signal) / fs)
    x = fill_gaps(np.asarray(signal[int(lo * fs) : int(hi * fs)], dtype=float))
    if abs(fs - MODEL_FS) > 1e-9:
        ratio = Fraction(MODEL_FS / fs).limit_denominator(1000)
        x = resample_poly(x, ratio.numerator, ratio.denominator)
    y = preprocess(x, MODEL_FS)
    t = int(lo * fs) / fs + np.arange(len(y)) / MODEL_FS
    inside = (table.time_s >= start_s) & (table.time_s < start_s + width_s)
    beats = table[inside]
    curves = []
    if len(beats):
        samples = np.clip(np.round((beats["time_s"].to_numpy() - t[0]) * MODEL_FS).astype(int),
                          0, len(y) - 1)
        waves, mean, std = cut(y, samples)
        r = reconstruct(det.masked, _hide(net_input(beats, waves)))[:, 0, CENTRE]
        offsets = (np.arange(0, 2 * HALF, 2) - HALF)[CENTRE] / MODEL_FS
        for s, row, m, d in zip(samples, r, mean[:, 0], std[:, 0]):
            curves.append((t[s] + offsets, row * d + m))
    keep = (t >= start_s) & (t < start_s + width_s)
    return t[keep], y[keep], curves


def save_deep(det: DeepDetector, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": FORMAT, "n_beats": det.n_beats, "sweep_columns": list(det.sweep.columns)}
    arrays = {f"{n}:{k}": v for n in NETS for k, v in getattr(det, n).items()}
    np.savez_compressed(path, meta=json.dumps(meta), sweep=det.sweep.to_numpy(dtype=float), **arrays)
    return path


def load_deep(path) -> DeepDetector:
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: unknown detector file format {meta.get('format')}")
        nets = {n: {k.split(":", 1)[1]: f[k] for k in f.files if k.startswith(n + ":")} for n in NETS}
        sweep = pd.DataFrame(f["sweep"], columns=meta["sweep_columns"])
    return DeepDetector(sweep=sweep, n_beats=meta["n_beats"], **nets)
