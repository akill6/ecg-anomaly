"""Stretches of a long recording that a reader should check: possibly no readable ECG there.

Only a hint: nothing is removed, no alarm, episode or verdict changes. A 10 s window looks
unreadable when it has no sharp peaks (kurtosis of the filtered signal below 6) AND its beats do
not look like each other (median correlation with their median shape below 0.90). A 10 min stretch
is reported when more than 30 % of its windows look like that. Stretches with less than 5 min of
signal are not judged. The absence of a warning does NOT mean the signal is clean: short
disturbances and part of the real noise are not caught. A long unusual waveform (for example
ventricular flutter) can trigger it too, so the text never calls the stretch "noise" for certain.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from ..preprocessing import preprocess
from .af_report import rpeak_times

WIN_S = 10.0
STRETCH_S = 600.0
STRETCH_SHARE = 0.30
MIN_WINDOWS = 30            # 5 min
MAX_KURTOSIS = 6.0
MAX_BEAT_CORR = 0.90


def window_flags(x: np.ndarray, fs: float, bad: np.ndarray) -> list[tuple[float, bool]]:
    """(start [s], looks unreadable) of every 10 s window that has a signal.

    ``x``: the signal with its gaps filled; ``bad``: True where there is no reliable signal.
    """
    y = preprocess(x, fs)
    peaks = np.round(rpeak_times(x, fs, "r")["time_s"].to_numpy() * fs).astype(int)
    w, half = int(WIN_S * fs), int(0.25 * fs)
    rows = []
    for a in range(0, len(y) - w + 1, w):
        if bad[a:a + w].mean() > 0.5:             # flat or missing: reported as not analysed
            continue
        p = peaks[(peaks >= a + half) & (peaks < a + w - half)]
        corr = 0.0
        if len(p) >= 4:
            beats = np.stack([y[i - half:i + half] for i in p])
            template = np.median(beats, axis=0)
            if template.std() > 0:
                corr = float(np.median([np.corrcoef(b, template)[0, 1] if b.std() > 0 else 0.0
                                        for b in beats]))
        sharp = float(kurtosis(y[a:a + w], fisher=False))
        rows.append((a / fs, bool(sharp < MAX_KURTOSIS and corr < MAX_BEAT_CORR)))
    return rows


def stretches_to_check(windows: list[tuple[float, bool]], total_s: float) -> list[tuple[float, float]]:
    """(start_s, end_s) of the reported 10 min stretches; neighbours are joined."""
    groups: dict[int, list[bool]] = {}
    for start, flag in windows:
        groups.setdefault(int(start // STRETCH_S), []).append(flag)
    out: list[tuple[float, float]] = []
    for k in sorted(groups):
        g = groups[k]
        if len(g) < MIN_WINDOWS or sum(g) / len(g) <= STRETCH_SHARE:
            continue
        a, b = k * STRETCH_S, min((k + 1) * STRETCH_S, total_s)
        if out and out[-1][1] >= a:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out
