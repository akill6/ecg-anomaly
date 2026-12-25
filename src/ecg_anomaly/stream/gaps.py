"""Places without a reliable signal: do not draw conclusions there, and say so.

Unreliable are missing samples (NaN / inf) and a flat line of at least ``FLAT_S`` seconds (lead off,
saturation). A dropout of up to ``BRIDGE_S`` seconds is only interpolated. Around anything longer,
plus ``MARGIN_S`` seconds on both sides, nothing is reported: a bridged hole looks like a pause of
the heart and raised false alarms. Holes longer than ``SPLIT_S`` also cut the signal, so that no RR
interval or filter runs across them; a piece shorter than ``MIN_SEGMENT_S`` is not analysed.
"""

from __future__ import annotations

import numpy as np

BRIDGE_S = 0.02
FLAT_S = 1.0
MARGIN_S = 2.0
SPLIT_S = 2.0
MIN_SEGMENT_S = 10.0


def _runs(mask: np.ndarray) -> list:
    """Sample ranges ``(a, b)`` where ``mask`` is true."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _merge(ranges: list) -> list:
    out: list = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def unreliable(signal, fs: float) -> np.ndarray:
    """True for every sample that is missing or part of a flat line."""
    x = np.asarray(signal, dtype=float)
    bad = ~np.isfinite(x)
    for a, b in _runs(np.diff(x) == 0):          # samples a..b (inclusive) hold one value
        if b + 1 - a >= FLAT_S * fs:
            bad[a:b + 1] = True
    return bad


def fill_gaps(signal, bad: np.ndarray | None = None) -> np.ndarray:
    """The signal with the ``bad`` (default: non-finite) samples replaced by linear interpolation,
    same length. A signal without such samples is returned unchanged."""
    x = np.asarray(signal, dtype=float)
    bad = ~np.isfinite(x) if bad is None else bad | ~np.isfinite(x)
    if not bad.any():
        return x
    if bad.all():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    return np.interp(idx, idx[~bad], x[~bad])


def plan(bad: np.ndarray, fs: float) -> tuple[list, list, int]:
    """``(segments, excluded, n_bridged)``: sample ranges to process, sample ranges with no
    conclusions, and the number of interpolated samples that do count as analysed."""
    n = len(bad)
    holes = [(a, b) for a, b in _runs(bad) if b - a > BRIDGE_S * fs]
    margin = int(round(MARGIN_S * fs))
    excluded = [(max(a - margin, 0), min(b + margin, n)) for a, b in holes]
    segments, pos = [], 0
    for a, b in [*[h for h in holes if h[1] - h[0] > SPLIT_S * fs], (n, n)]:
        if a > pos:
            whole = pos == 0 and a == n
            if (whole or a - pos >= MIN_SEGMENT_S * fs) and not bad[pos:a].all():
                segments.append((pos, a))
            else:
                excluded.append((pos, a))
        if b > a:
            excluded.append((a, b))
        pos = b
    excluded = _merge(excluded)
    counted = bad.copy()
    for a, b in excluded:
        counted[a:b] = False
    return segments, excluded, int(counted.sum())
