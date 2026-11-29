"""Read an uploaded ECG file (CSV / TXT / npy) into numeric columns."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

MAX_COLUMNS = 64


def _delimiter(lines: list[str]) -> str | None:
    """Most consistent of ; tab , space over the first lines (None: one column)."""
    best, best_n = None, 0
    for d in (";", "\t", ",", " "):
        counts = [ln.strip().count(d) for ln in lines if ln.strip()]
        if counts and min(counts) > 0 and len(set(counts)) == 1 and counts[0] > best_n:
            best, best_n = d, counts[0]
    return best


def parse_signal(name: str, data: bytes) -> pd.DataFrame:
    """Numeric columns of an uploaded file. CSV / TXT: semicolon, tab, comma or space separated,
    decimal point or decimal comma (when the separator is not a comma), with or without a header
    row. npy: a 1-D signal or a 2-D array (one column per lead).

    Raises ``ValueError`` with a readable message when nothing numeric is found.
    """
    if name.lower().endswith(".npy"):
        arr = np.load(io.BytesIO(data), allow_pickle=False)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.number):
            raise ValueError("the .npy file must hold a numeric 1-D or 2-D array")
        return pd.DataFrame(arr.astype(float), columns=[f"column {i + 1}" for i in range(arr.shape[1])])
    text = data.decode("utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("the file is empty")
    d = _delimiter(lines[1:200] or lines)
    if d in (";", "\t", " "):
        text = text.replace(",", ".")                    # decimal comma
    rows = [ln.strip().split(d) if d else [ln.strip()] for ln in text.splitlines() if ln.strip()]
    width = max(len(r) for r in rows)
    first = pd.to_numeric(pd.Series(rows[0]), errors="coerce")
    header = bool(first.isna().any())
    names = [s.strip() for s in rows[0]] if header else [f"column {i + 1}" for i in range(width)]
    body = rows[1:] if header else rows
    df = pd.DataFrame([r + [""] * (width - len(r)) for r in body]).apply(pd.to_numeric, errors="coerce")
    df.columns = (names + [f"column {i + 1}" for i in range(len(names), width)])[:width]
    keep = [c for c in df.columns if df[c].notna().mean() > 0.9]
    if not keep:
        raise ValueError("no numeric column found")
    out = df[keep[:MAX_COLUMNS]].dropna().reset_index(drop=True)
    if len(out) < 10:
        raise ValueError("fewer than 10 numeric rows")
    return out
