"""Read an uploaded ECG file (CSV / TXT / npy) into numeric columns."""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

MAX_COLUMNS = 64

_ONE_NUMBER = re.compile(r"(-?\d+(,\d+)?|nan)?", re.IGNORECASE)   # at most one comma
_SURE_DECIMAL = re.compile(r"-0,|.*,0\d")                         # "-0,3", "0,05": not two integers
_TIME_NAME = re.compile(r"\W*(time|timestamp|t|sec|secs|seconds|ms|msec|sample|samples|index|idx|elapsed)"
                        r"(?![a-z])|#$|unnamed: ?0$", re.IGNORECASE)


def _comma_kind(lines: list[str]) -> str | None:
    """For text with at most one comma per line and no header naming two columns: "decimal",
    "separator", "ambiguous" or None (not such a file)."""
    cells = [ln.strip() for ln in lines]
    if cells and not _ONE_NUMBER.fullmatch(cells[0]):      # a header row
        if "," in cells[0]:
            return None                                    # it names two columns
        cells = cells[1:]
    if not all(_ONE_NUMBER.fullmatch(c) for c in cells) or not any("," in c for c in cells):
        return None
    if any("," not in c and c for c in cells):
        return "decimal"                                   # a bare number or nan: one column
    if any(_SURE_DECIMAL.match(c) for c in cells):
        return "decimal"
    return _by_behaviour(cells)


def _by_behaviour(cells: list[str]) -> str:
    """Tell two integer leads from one decimal signal by how the numbers change from line to line.
    Returns "decimal", "separator" or, when the signs are not clear, "ambiguous"."""
    pairs = np.array([c.split(",") for c in cells if "," in c], dtype=float)
    if len(pairs) < 100:
        return "ambiguous"
    first, second = pairs[:, 0], pairs[:, 1]

    def jumps(v: np.ndarray) -> float:
        spread = np.percentile(v, 95) - np.percentile(v, 5)
        return float(np.median(np.abs(np.diff(v))) / spread) if spread > 0 else 0.0

    levels = len(np.unique(first))
    if levels <= 3 or jumps(second) > 0.2:     # flat whole part, or digits after the comma jump about
        return "decimal"
    if levels >= 20 and len(np.unique(second)) >= 20 and max(jumps(first), jumps(second)) < 0.08:
        return "separator"                     # both sides move smoothly like two leads
    return "ambiguous"


def time_columns(table: pd.DataFrame) -> list[str]:
    """Columns that hold time or a sample counter, not ECG: evenly rising, or named so and never
    falling."""
    out = []
    for c in table.columns:
        v = table[c].to_numpy(dtype=float)
        at = np.flatnonzero(np.isfinite(v))
        if len(at) < 10:
            continue
        v = v[at]
        d = np.diff(v)
        if v[-1] <= v[0] or (d < 0).any():
            continue
        step = (v[-1] - v[0]) / (at[-1] - at[0])
        even = (d > 0).all() and np.abs(v - v[0] - step * (at - at[0])).max() <= 2 * step
        if even or _TIME_NAME.match(str(c).strip()):
            out.append(c)
    return out


def time_rate(table: pd.DataFrame, column: str) -> float | None:
    """Sampling rate in Hz read from a time column; None when its unit is not clear."""
    v = table[column].to_numpy(dtype=float)
    at = np.flatnonzero(np.isfinite(v))
    step = (v[at][-1] - v[at][0]) / (at[-1] - at[0])
    name = str(column).strip().lower()
    if step <= 0:
        return None
    if re.search(r"(?<![a-z])(ms|msec|millis\w*)(?![a-z])", name):
        step /= 1000.0
    elif not (re.match(r"\W*(time|timestamp|t|sec|secs|seconds|elapsed)(?![a-z])", name) and step < 0.5):
        return None
    rate = 1.0 / step
    return float(round(rate)) if abs(rate - round(rate)) < 0.005 * rate else round(rate, 2)


_COMMA_NUMBER = re.compile(r"[+-]?\d+(,\d+)?([eE][+-]?\d+)?|nan", re.IGNORECASE)


def _delimiter(lines: list[str]) -> str | None:
    """Most consistent of ; tab , space over the first lines (None: one column)."""
    rows = [ln.strip() for ln in lines if ln.strip()]
    # A semicolon or a tab never belongs to a number, so it wins over commas, which may be decimal
    # signs ("0,004;-0,125" is two columns, not three). The same for spaces between such numbers.
    for d in (";", "\t"):
        counts = {ln.count(d) for ln in rows}
        if len(counts) == 1 and min(counts, default=0) > 0:
            return d
    if rows and " " in rows[0] and len({ln.count(" ") for ln in rows}) == 1 \
            and all(_COMMA_NUMBER.fullmatch(c) for ln in rows for c in ln.split(" ")):
        return " "
    best, best_n = None, 0
    for d in (";", "\t", ",", " "):
        counts = [ln.strip().count(d) for ln in lines if ln.strip()]
        if counts and min(counts) > 0 and len(set(counts)) == 1 and counts[0] > best_n:
            best, best_n = d, counts[0]
    return best


def parse_signal(name: str, data: bytes, comma: str | None = None) -> pd.DataFrame:
    """Numeric columns of an uploaded file. CSV / TXT: semicolon, tab, comma or space separated,
    decimal point or decimal comma (when the separator is not a comma), with or without a header
    row. npy: a 1-D signal or a 2-D array (one column per lead).

    ``comma`` ("decimal" or "separator") settles a file where a comma could be either; without it
    such a file is split into columns and ``result.attrs["comma_ambiguous"]`` is True.

    Raises ``ValueError`` with a readable message when nothing numeric is found.
    """
    if name.lower().endswith(".npy"):
        try:
            arr = np.load(io.BytesIO(data), allow_pickle=False)
        except Exception:                    # numpy's own message suggests loading the file unsafely
            raise ValueError("this is not a numeric .npy array file") from None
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
    kind = _comma_kind(lines) if d in (",", None) else None
    if kind and (comma == "decimal" or (comma is None and kind == "decimal")):
        text, d = text.replace(",", "."), None
    if d in (";", "\t", " "):
        text = text.replace(",", ".")                    # decimal comma
    everything = text.strip().splitlines()
    blank = sum(not ln.strip() for ln in everything)
    if d is None and blank < 0.4 * len(everything):      # one column: an empty line is a missing sample
        rows = [[ln.strip()] for ln in everything]
    else:
        rows = [ln.strip().split(d) if d else [ln.strip()] for ln in everything if ln.strip()]
    width = max(len(r) for r in rows)
    first = pd.to_numeric(pd.Series(rows[0]), errors="coerce")
    header = bool(first.isna().any())
    names = [s.strip() for s in rows[0]] if header else [f"column {i + 1}" for i in range(width)]
    body = rows[1:] if header else rows
    if not body:
        raise ValueError("no numbers in the file")
    df = pd.DataFrame([r + [""] * (width - len(r)) for r in body]).apply(pd.to_numeric, errors="coerce")
    df.columns = (names + [f"column {i + 1}" for i in range(len(names), width)])[:width]
    keep = [c for c in df.columns if df[c].notna().mean() > 0.9]
    if not keep:                                         # a recording with many dropouts
        keep = [c for c in df.columns if df[c].notna().mean() >= 0.3]
    if not keep:
        raise ValueError("no numeric column found")
    out = df[keep[:MAX_COLUMNS]]
    filled = np.flatnonzero(out.notna().any(axis=1).to_numpy())
    if len(filled) < 10:
        raise ValueError("fewer than 10 numeric rows")
    # Missing values inside the recording stay as NaN (dropping them would shift the time axis).
    out = out.iloc[filled[0]:filled[-1] + 1].reset_index(drop=True)
    out.attrs["comma_ambiguous"] = kind == "ambiguous" and comma is None
    if d == "," and len(rows[0]) > 1:
        out.attrs["comma"] = "separator"
    elif (kind and d is None) or (d in (";", "\t", " ") and "," in data.decode("utf-8-sig", "replace")):
        out.attrs["comma"] = "decimal"
    else:
        out.attrs["comma"] = None
    if out.attrs["comma_ambiguous"]:
        out.attrs["comma"] = None
    return out
