"""Signal quality per beat (no labels): is this beat inside a noisy or unusable stretch?

Three numbers per beat, all relative to the recording's own typical level so that they do not
depend on gain or lead:

* ``noise_ratio``: background high-frequency noise in the beat's 2 s window (median absolute
  value of the signal above 30 Hz, which the QRS complexes barely move) divided by the record's
  median of that value. About 1 for a clean stretch, large for muscle noise or electrode motion.
* ``p2p_ratio``: peak-to-peak range of the filtered signal in the window divided by the record's
  median window range (large: baseline jumps, saturation).
* ``bad``: the existing ``bad_segment_mask`` (flat line or extreme range).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..preprocessing import bad_segment_mask, highpass, preprocess


def beat_quality(signal, fs: float, samples, win_s: float = 2.0) -> pd.DataFrame:
    """Quality numbers of the beats at ``samples`` (sample indices of the same signal)."""
    x = np.asarray(signal, dtype=float)
    n, w = len(x), max(int(win_s * fs), 1)
    nwin = int(np.ceil(n / w))
    hf = np.abs(highpass(x, fs, min(30.0, 0.45 * fs), order=4))
    y = preprocess(x, fs)
    noise = np.array([np.median(hf[i * w:(i + 1) * w]) for i in range(nwin)])
    p2p = np.array([np.ptp(y[i * w:(i + 1) * w]) for i in range(nwin)])

    def rel(v):
        pos = v[v > 0]
        return v / (np.median(pos) if pos.size else 1.0)

    bad = bad_segment_mask(y, fs, win_s)
    idx = np.clip(np.asarray(samples, dtype=int), 0, n - 1)
    return pd.DataFrame({"sample": np.asarray(samples, dtype=int),
                         "noise_ratio": rel(noise)[idx // w], "p2p_ratio": rel(p2p)[idx // w],
                         "bad": bad[idx]})
