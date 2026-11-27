"""Process a very long recording piece by piece (memory use does not grow with its length).

The signal is cut into chunks of ``chunk_s`` seconds with ``overlap_s`` seconds of context on both
sides. Each chunk goes through the same pipeline as a whole record (filter, R peaks, beats,
features); only the beats inside the chunk's own (non-overlapping) core are kept, so the filter
edge effects and the half-known RR intervals at the chunk borders are discarded. ``signal`` may be
any array-like that supports slicing (e.g. ``numpy.memmap``), so the full recording never has to
be in memory at once.

Features that look at the whole record in the offline pipeline (the median QRS amplitude used for
the relative amplitude) are computed inside each chunk instead, i.e. they follow the signal
locally. The result is therefore close to, not identical to, the whole-record table; use
``scripts/stream_check.py`` to measure the difference on real records.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..beats import detect_rpeaks, extract_beats
from ..features.beat_features import beat_feature_table
from ..features.dataset import POST_S, PRE_S
from ..preprocessing import preprocess


def chunk_bounds(n: int, fs: float, chunk_s: float = 600.0, overlap_s: float = 60.0):
    """Yield ``(core_start, core_end, ctx_start, ctx_end)`` sample indices covering ``range(n)``."""
    if chunk_s <= 0 or overlap_s < 0:
        raise ValueError("chunk_s must be positive and overlap_s non-negative")
    step, ov = int(round(chunk_s * fs)), int(round(overlap_s * fs))
    for a in range(0, n, step):
        b = min(a + step, n)
        yield a, b, max(a - ov, 0), min(b + ov, n)


def process_signal_chunked(signal, fs: float, chunk_s: float = 600.0, overlap_s: float = 60.0,
                           pre_s: float = PRE_S, post_s: float = POST_S, record: str = "rec",
                           keep_beats: bool = True):
    """Beat table (and z-scored beats) of a long single-channel signal.

    Returns ``(table, beats)``; ``table`` has ``record``, ``sample``, ``time_s`` and the beat
    features (no labels). ``keep_beats=False`` skips the beat matrix (``beats`` is ``None``) when
    only the features are needed.
    """
    n = len(signal)
    tabs, beats_out = [], []
    pre = int(round(pre_s * fs))
    for a, b, lo, hi in chunk_bounds(n, fs, chunk_s, overlap_s):
        y = preprocess(np.asarray(signal[lo:hi], dtype=float), fs)
        peaks = detect_rpeaks(y, fs)
        raw, kept = extract_beats(y, peaks, fs, pre_s, post_s, normalize="none")
        if len(kept) < 3:
            continue
        bz, _ = extract_beats(y, peaks, fs, pre_s, post_s, normalize="zscore")
        tab = beat_feature_table(raw, bz, kept, fs, pre)
        glob = kept + lo
        keep = (glob >= a) & (glob < b)
        if not keep.any():
            continue
        tab = tab[keep].reset_index(drop=True)
        tab.insert(0, "time_s", glob[keep] / fs)
        tab.insert(0, "sample", glob[keep])
        tab.insert(0, "record", record)
        tabs.append(tab)
        if keep_beats:
            beats_out.append(bz[keep].astype(np.float32))
    if not tabs:
        return pd.DataFrame(), None
    table = pd.concat(tabs, ignore_index=True)    # cores are disjoint: no beat appears twice
    beats = np.concatenate(beats_out) if keep_beats else None
    return table, beats
