"""MIT-BIH Arrhythmia Database: download, loading, AAMI labels and inter-patient splits."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

# --- records -------------------------------------------------------------------------

# Records with a pacemaker, excluded by convention (AAMI recommendation).
PACED = ["102", "104", "107", "217"]

# Inter-patient split of de Chazal et al. (2004).
DS1 = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
]
DS2 = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]
# Records held out of DS1 for validation (thresholds / early stopping). Configurable.
DEFAULT_VAL = ["112", "115", "122", "209"]

# --- beat annotations -> AAMI classes ---------------------------------------------------

AAMI_MAP = {
    **dict.fromkeys(["N", "L", "R", "e", "j"], "N"),
    **dict.fromkeys(["A", "a", "J", "S"], "S"),
    **dict.fromkeys(["V", "E"], "V"),
    "F": "F",
    **dict.fromkeys(["/", "f", "Q"], "Q"),
}
BEAT_SYMBOLS = set(AAMI_MAP)


def split_records(val: list[str] | None = None) -> dict[str, list[str]]:
    """train = DS1 minus validation records, val, test = DS2 (all patient-disjoint by record).

    Caveat: records 201 (DS1) and 202 (DS2) come from the same patient, a known small leak
    in the de Chazal split. Drop one of them if you want a strictly patient-disjoint test.
    """
    val = DEFAULT_VAL if val is None else val
    return {"train": [r for r in DS1 if r not in val], "val": list(val), "test": list(DS2)}


# --- download / load --------------------------------------------------------------------


def download_database(
    db: str,
    dest: str | Path,
    records: list[str] | None = None,
    retries: int = 5,
    wait_s: float = 5.0,
    required: tuple[str, ...] = ("hea", "dat", "atr"),
) -> list[str]:
    """Download a PhysioNet database (e.g. 'mitdb', 'nsrdb') record by record into ``dest``.

    Records that are already complete (every extension in ``required`` present: header, signal
    and beat annotations) are skipped, so a record whose download stopped halfway is fetched
    again. Every record is
    retried with growing pauses, so transient server errors (HTTP 502/503) do not force a full
    restart: just run the command again. Returns the list of records that still failed.
    """
    import time

    import wfdb

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = list(records) if records else list(wfdb.get_record_list(db))
    failed: list[str] = []
    for i, name in enumerate(names, 1):
        if all((dest / f"{name}.{ext}").exists() for ext in required):
            print(f"[{i}/{len(names)}] {name}: already downloaded")
            continue
        for attempt in range(1, retries + 1):
            try:
                wfdb.dl_database(db, dl_dir=str(dest), records=[name])
                print(f"[{i}/{len(names)}] {name}: ok")
                break
            except Exception as exc:  # network / server errors
                print(f"[{i}/{len(names)}] {name}: attempt {attempt}/{retries} failed: {exc}")
                if attempt == retries:
                    failed.append(name)
                else:
                    time.sleep(wait_s * attempt)
    return failed


@dataclass
class EcgRecord:
    name: str
    fs: float
    signal: np.ndarray
    lead: str
    ann_samples: np.ndarray  # beat annotation positions (samples at ``fs``)
    ann_symbols: np.ndarray  # original MIT-BIH symbols

    @property
    def ann_classes(self) -> np.ndarray:
        return np.array([AAMI_MAP[s] for s in self.ann_symbols])


def load_record(
    name: str, data_dir: str | Path, target_fs: float | None = None, lead: str | None = None
) -> EcgRecord:
    """Load one record (preferring MLII), keep beat annotations, optionally resample."""
    path = str(Path(data_dir) / name)
    for ext in ("hea", "dat", "atr"):
        if not Path(f"{path}.{ext}").exists():
            raise FileNotFoundError(
                f"{path}.{ext} is missing: the download of record {name} is incomplete. "
                "Run scripts/download_data.py again for this database.")
    import wfdb

    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    names = list(rec.sig_name)
    if lead in names:
        ch = names.index(lead)
    elif "MLII" in names:
        ch = names.index("MLII")
    else:
        ch = 0
    sig = np.asarray(rec.p_signal[:, ch], dtype=float)
    fs = float(rec.fs)

    symbols = np.asarray(ann.symbol)
    samples = np.asarray(ann.sample, dtype=int)
    keep = np.isin(symbols, list(BEAT_SYMBOLS))
    samples, symbols = samples[keep], symbols[keep]

    if target_fs and abs(target_fs - fs) > 1e-9:
        ratio = Fraction(target_fs / fs).limit_denominator(1000)
        sig = resample_poly(sig, ratio.numerator, ratio.denominator)
        samples = np.clip(np.round(samples * target_fs / fs).astype(int), 0, len(sig) - 1)
        fs = float(target_fs)

    return EcgRecord(name, fs, sig, names[ch], samples, symbols)


def label_detected_peaks(
    peaks, rec: EcgRecord, tol_s: float = 0.15
) -> np.ndarray:
    """AAMI class of the annotation nearest to each detected peak ('' if none within tol)."""
    peaks = np.asarray(peaks)
    labels = np.full(len(peaks), "", dtype=object)
    if len(rec.ann_samples) == 0 or len(peaks) == 0:
        return labels
    classes = rec.ann_classes
    j = np.searchsorted(rec.ann_samples, peaks)
    for i, p in enumerate(peaks):
        cands = [k for k in (j[i] - 1, j[i]) if 0 <= k < len(rec.ann_samples)]
        k = min(cands, key=lambda k: abs(rec.ann_samples[k] - p))
        if abs(rec.ann_samples[k] - p) <= tol_s * rec.fs:
            labels[i] = classes[k]
    return labels
