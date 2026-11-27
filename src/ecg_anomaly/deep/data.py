"""Network inputs: the beat waveform, optionally with two rhythm channels.

A beat window is aligned on its R peak, so a premature beat looks like a normal one in shape:
what makes it premature is the timing. The optional rhythm channels carry
``log(RR_prev / median RR)`` and ``log(RR_next / median RR)`` as constant channels, so the
autoencoder also has to reproduce the rhythm and a premature / compensatory-pause pattern raises
its reconstruction error. Both are relative to the patient's local median RR, so they are
comparable between patients.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTEXTS = ("shape", "rhythm")


def rhythm_channels(table: pd.DataFrame, clip: float = 1.0) -> np.ndarray:
    """``(n, 2)`` array: log RR ratios (previous, next), clipped to ``[-clip, clip]``, NaN -> 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.log(table[["ratio_prev", "ratio_next"]].to_numpy(dtype=float))
    r = np.nan_to_num(r, nan=0.0, posinf=clip, neginf=-clip)
    return np.clip(r, -clip, clip).astype(np.float32)


def build_inputs(table: pd.DataFrame, beats, context: str = "shape", clip: float = 1.0) -> np.ndarray:
    """``(n, C, L)`` float32 input; ``C = 1`` (``shape``) or ``3`` (``rhythm``).

    Row ``i`` of ``table`` must belong to ``beats[i]`` (as saved by ``save_dataset``).
    """
    if context not in CONTEXTS:
        raise ValueError(f"context must be one of {CONTEXTS}")
    beats = np.asarray(beats, dtype=np.float32)
    if len(table) != len(beats):
        raise ValueError(f"table has {len(table)} rows but there are {len(beats)} beats")
    x = beats[:, None, :]
    if context == "shape":
        return np.ascontiguousarray(x)
    rr = rhythm_channels(table, clip)[:, :, None] * np.ones((1, 1, beats.shape[1]), np.float32)
    return np.ascontiguousarray(np.concatenate([x, rr], axis=1))


def split_records(records, val_fraction: float = 0.15, seed: int = 0):
    """Patient-wise split into (train, validation) record lists, e.g. for early stopping."""
    names = sorted(set(records))
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    n_val = max(1, int(round(val_fraction * len(names))))
    return names[n_val:], names[:n_val]


def beat_error(x: np.ndarray, recon: np.ndarray, rr_weight: float = 1.0) -> np.ndarray:
    """Per-beat reconstruction error: MSE of the waveform + ``rr_weight`` * MSE of rhythm channels."""
    d = (np.asarray(x, dtype=float) - np.asarray(recon, dtype=float)) ** 2
    err = d[:, 0, :].mean(axis=1)
    if d.shape[1] > 1:
        err = err + rr_weight * d[:, 1:, :].mean(axis=(1, 2))
    return err
