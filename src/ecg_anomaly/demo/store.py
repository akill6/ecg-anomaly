"""Save and load a fitted detector, so that an app starts in seconds instead of fitting for minutes.

A detector file is a pickle of ``{"detector": Detector, "meta": {...}}``. Pickle files can run code
when loaded: load only files you built yourself (``scripts/build_detector.py``). The scikit-learn
version is stored and a mismatch raises a clear error (a model from another version may break).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import sklearn

from .core import Detector

FORMAT = 1


def save_detector(det: Detector, path, note: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": FORMAT, "sklearn": sklearn.__version__, "transform": det.transform,
            "n_beats": det.n_beats, "note": note}
    path.write_bytes(pickle.dumps({"detector": det, "meta": meta}, protocol=pickle.HIGHEST_PROTOCOL))
    return path


def load_detector(path) -> Detector:
    obj = pickle.loads(Path(path).read_bytes())          # noqa: S301 (own files only, see module doc)
    meta = obj.get("meta", {})
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: unknown detector file format {meta.get('format')}")
    if meta.get("sklearn") != sklearn.__version__:
        raise ValueError(f"{path} was built with scikit-learn {meta.get('sklearn')}, this is "
                         f"{sklearn.__version__}: rebuild it with scripts/build_detector.py")
    return obj["detector"]


def detector_info(path) -> dict:
    """Metadata without trusting the detector inside (still unpickles: own files only)."""
    return pickle.loads(Path(path).read_bytes())["meta"]    # noqa: S301
