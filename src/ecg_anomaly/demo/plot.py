"""Plot an ECG window with the alarm episodes shaded (matplotlib only)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..preprocessing import preprocess


def plot_alarms(signal, fs: float, result, start_s: float = 0.0, width_s: float = 30.0,
                ann_samples=None, ann_symbols=None):
    """Filtered ECG in ``[start_s, start_s + width_s)``; alarm episodes shaded, alarmed beats
    marked; reference annotations (if given) drawn as small letters under the trace."""
    n = len(signal)
    a, b = int(max(start_s, 0) * fs), int(min(start_s + width_s, n / fs) * fs)
    pad = int(5 * fs)                                  # filter context outside the window
    lo, hi = max(a - pad, 0), min(b + pad, n)
    y = preprocess(np.asarray(signal[lo:hi], dtype=float), fs)[a - lo: b - lo]
    t = np.arange(a, b) / fs
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(t, y, color="#2b2b2b", lw=0.8)
    for _, e in result.episodes.iterrows():
        if e.end >= t[0] and e.start <= t[-1]:
            ax.axvspan(e.start - 0.15, e.end + 0.15, color="#e08a2c", alpha=0.28, lw=0)
    if result.af_episodes is not None:                # irregular rhythm: blue strip at the bottom
        for _, e in result.af_episodes.iterrows():
            if e.end >= t[0] and e.start <= t[-1]:
                ax.axvspan(e.start, e.end, ymin=0, ymax=0.06, color="#3b6fb6", alpha=0.85, lw=0)
    tab = result.table
    inside = tab[(tab.time_s >= t[0]) & (tab.time_s <= t[-1]) & tab.alarm]
    if len(inside):
        idx = np.clip((inside["sample"].to_numpy() - a), 0, len(y) - 1)
        ax.plot(inside["time_s"], y[idx], "v", color="#c0392b", ms=6, label="alarmed beat")
    if ann_samples is not None:
        m = (ann_samples >= a) & (ann_samples < b)
        ymin = y.min() - 0.12 * np.ptp(y)
        for s, c in zip(np.asarray(ann_samples)[m], np.asarray(ann_symbols)[m]):
            ax.text(s / fs, ymin, str(c), ha="center", va="top", fontsize=8,
                    color="#8a1f1f" if c not in "NLRej" else "#777")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time [s]")
    ax.set_ylabel("filtered ECG")
    ax.spines[["top", "right"]].set_visible(False)
    if len(inside):
        ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig
