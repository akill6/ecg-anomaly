"""Strict check of a file uploaded to the PUBLIC site: only what surely is a plain table of numbers
(.csv / .txt) or a plain numeric array (.npy) gets further. Everything else is refused before the
normal reader sees it. The file is only ever read as data, never run or saved.
"""

from __future__ import annotations

import io
import re

import numpy as np

MAX_MB = 30
MAX_SECONDS = 2 * 3600              # about 1 GB of memory at the peak; longer: run the app locally
MAX_SAMPLES = 1_800_000             # 2 h at 250 Hz
MAX_COLUMNS = 64
MAX_CELLS = 4 * MAX_SAMPLES           # rows x columns
MAX_HEADER = 500
MAX_LINE = 2000

_MISSING = re.compile(r"(?i)\b(nan|inf)\b")
_NOT_NUMERIC = re.compile(r"[^0-9eE+\-.,;\t \r\n]")
_LONG_LINE = re.compile(r"[^\n]{%d}" % (MAX_LINE + 1))


def check_upload(name: str, data: bytes) -> None:
    """Raise ``ValueError`` with a readable reason when the file may not be processed."""
    if len(data) > MAX_MB * 1024 * 1024:
        raise ValueError(f"the file is larger than {MAX_MB} MB; run the program on your computer")
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext == "npy":
        _check_npy(data)
    elif ext in ("csv", "txt"):
        _check_text(data)
    else:
        raise ValueError("only .csv, .txt and .npy files are accepted")


def check_length(samples: int, fs: float) -> None:
    if samples > MAX_SAMPLES or samples / fs > MAX_SECONDS:
        raise ValueError(f"the recording is too long for this site (up to {MAX_SECONDS // 3600} hours "
                         "at 250 Hz); run the program on your computer")


def _check_text(data: bytes) -> None:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("this is not a text file") from None
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text:
        raise ValueError("the file is empty")
    if text.count("\n") > MAX_SAMPLES:
        raise ValueError("too many lines for this site; run the program on your computer")
    if _LONG_LINE.search(text):
        raise ValueError("a line is too long")
    first, _, rest = text.partition("\n")
    if _NOT_NUMERIC.search(_MISSING.sub("", first)):            # a header row
        if len(first) > MAX_HEADER or not first.replace("\t", " ").isprintable():
            raise ValueError("the first line is not a usable header")
    else:
        rest = text
    if _NOT_NUMERIC.search(_MISSING.sub("", rest)):
        raise ValueError("below the header only numbers are accepted")
    if not re.search(r"\d", rest):
        raise ValueError("no numbers in the file")
    # EVERY line counts: the reader pads all rows to the widest one, so a single very wide line in a
    # long file would take gigabytes of memory.
    lines = text.split("\n")
    width = 1 + max(max(ln.count(d) for d in ",;\t ") for ln in lines)
    if width > MAX_COLUMNS:
        raise ValueError(f"more than {MAX_COLUMNS} columns")
    if len(lines) * width > MAX_CELLS:
        raise ValueError("the table is too large for this site; run the program on your computer")


def _check_npy(data: bytes) -> None:
    """Read only the header first, so a small file cannot ask for a huge array."""
    f = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(f)
        read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, _, dtype = read[version](f)
    except Exception:
        raise ValueError("this is not a .npy array file") from None
    if dtype.kind not in "iuf":
        raise ValueError("the .npy file must hold plain numbers")
    if len(shape) not in (1, 2) or (len(shape) == 2 and shape[1] > MAX_COLUMNS):
        raise ValueError("the .npy file must be a 1-D signal or a table of up to 64 columns")
    size = 1
    for n in shape:
        size *= n
    if not shape or shape[0] > MAX_SAMPLES or size > 4 * MAX_SAMPLES:
        raise ValueError("the array is too large for this site; run the program on your computer")
    if size * dtype.itemsize != len(data) - f.tell():
        raise ValueError("the .npy file is damaged or holds extra content")
