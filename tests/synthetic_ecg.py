"""Synthetic ECG with a regular rhythm and an irregularly irregular stretch (for tests)."""

import numpy as np


def irregular_ecg(seconds=240, fs=250.0, af_from=90.0, af_to=170.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    cur = 0.6
    while cur < seconds - 0.6:
        x += np.exp(-((t - cur) ** 2) / (2 * 0.012 ** 2))
        x += 0.25 * np.exp(-((t - cur - 0.25) ** 2) / (2 * 0.04 ** 2))
        cur += rng.uniform(0.45, 1.15) if af_from <= cur < af_to else 0.8 + 0.01 * rng.normal()
    return x + 0.3 * np.sin(2 * np.pi * 0.2 * t) + rng.normal(0, 0.02, n), af_from, af_to
