"""Demo core: fit a detector for a chosen sparsity transform, run it on a recording, list alarms.

Everything the Streamlit app and ``scripts/detect.py`` do lives here (no Streamlit import), so it
is testable. The model is the one chosen in the project: hand features, per-patient causal
normalisation (previous 300 beats, usable on a live stream), Isolation Forest, one pooled
threshold. The ``transform`` only changes which sparsity features (DCT / DFT / Haar / db2) enter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..evaluation.experiment import make_variants
from ..features import FEATURE_SETS, feature_set_for
from ..features.normalize import ABSOLUTE_COLS, per_record_normalize
from ..models import BaselineScorer
from ..stream import process_signal_chunked
from ..stream.af import AF_FEATURE, AF_THRESHOLD, merge_windows, rr_windows
from ..stream.calibration import oof_scores
from ..stream.quality import beat_quality
from ..stream.episodes import (
    alarm_episodes,
    episode_sweep,
    threshold_for_episode_rate,
    threshold_grid,
)

NORM = "patient-abs-causal"
NOISY_RATIO = 3.0       # beats in stretches with > 3x the record's typical high-frequency noise are
                        # marked "noisy" (a flag for the reader, alarms are NOT removed)
WINDOW = 300


@dataclass
class Detector:
    transform: str
    features: str
    cols: list
    models: list            # Isolation Forests with different seeds (scores are averaged)
    sweep: pd.DataFrame     # development beats: threshold -> false episodes per hour, sensitivity
    n_beats: int


@dataclass
class Analysis:
    table: pd.DataFrame     # one row per beat: time_s, sample, score, alarm (+ cls if annotated)
    episodes: pd.DataFrame  # start, end, duration, n_beats, peak_score
    thr: float
    target: float
    hours: float
    af_windows: pd.DataFrame | None = None   # RR-irregularity windows (30 s) with ``alarm``
    af_episodes: pd.DataFrame | None = None  # merged irregular-rhythm episodes (start, end, duration)

    @property
    def episodes_per_hour(self) -> float:
        return len(self.episodes) / self.hours if self.hours else float("nan")


def fit_detector(dev: pd.DataFrame, dev_durations: dict, transform: str = "dct", n_seeds: int = 5,
                 oof: bool = True, k: int = 5, n_estimators: int = 200, n_grid: int = 80,
                 gap_s: float = 3.0, tol_s: float = 2.0) -> Detector:
    """Fit on development beats (no labels used) and build the threshold table.

    The score is the mean of ``n_seeds`` Isolation Forests. With ``oof=True`` the threshold table
    comes from patient-wise out-of-fold scores (every development patient scored by a model that
    never saw it); with ``oof=False`` from the in-sample scores (faster, but optimistic). On a new
    recording the real false-alarm rate is typically 0.7-1.3 x the wanted one at 10 per hour.
    """
    fs_name = feature_set_for(transform)
    cols = FEATURE_SETS[fs_name]
    tr = make_variants(dev, [NORM], WINDOW)[NORM].reset_index(drop=True)
    dev = dev.reset_index(drop=True)
    X = tr[cols].to_numpy()
    seeds = tuple(range(n_seeds))
    models = [BaselineScorer("iforest", seed=sd, n_estimators=n_estimators).fit(X) for sd in seeds]
    s = (oof_scores(X, dev["record"].to_numpy(), seeds, k, n_estimators) if oof
         else np.mean([m.score(X) for m in models], axis=0))
    sweep = episode_sweep(dev, s, dev_durations, threshold_grid(dev, s, n_grid), gap_s, tol_s)
    return Detector(transform, fs_name, list(cols), models, sweep, len(dev))


def threshold_for(det: Detector, target_per_hour: float) -> float:
    """Lowest threshold with <= ``target_per_hour`` false alarm episodes per hour (development)."""
    return float(threshold_for_episode_rate(det.sweep, target_per_hour).thr)


def analyze(det: Detector, signal, fs: float, target_per_hour: float = 10.0,
            thr: float | None = None, record: str = "rec", chunk_s: float = 600.0,
            overlap_s: float = 60.0, gap_s: float = 3.0, labels: pd.Series | None = None,
            af_threshold: float = AF_THRESHOLD) -> Analysis:
    """Beats, scores and alarm episodes of one recording (processed chunk by chunk).

    ``thr`` overrides the threshold chosen for ``target_per_hour``. ``labels`` (optional, beat
    classes aligned to ``table['sample']`` by the caller) are only attached for display.
    """
    table, _ = process_signal_chunked(signal, fs, chunk_s, overlap_s, record=record,
                                      keep_beats=False)
    if table.empty:
        empty = pd.DataFrame(columns=["start", "end", "duration", "n_beats", "peak_score",
                                      "noisy_share", "noisy"])
        return Analysis(table, empty, np.nan, target_per_hour, len(signal) / fs / 3600.0,
                        None, pd.DataFrame(columns=["start", "end", "duration"]))
    normed = per_record_normalize(table, ABSOLUTE_COLS, window=WINDOW)
    X = normed[det.cols].to_numpy()
    table["score"] = np.mean([m.score(X) for m in det.models], axis=0)
    thr = threshold_for(det, target_per_hour) if thr is None else float(thr)
    table["alarm"] = table["score"] > thr
    if labels is not None:
        table["cls"] = labels.to_numpy()
    q = beat_quality(signal, fs, table["sample"].to_numpy())
    table["noisy"] = ((q["noise_ratio"] > NOISY_RATIO) | q["bad"]).to_numpy()
    ep = alarm_episodes(table["time_s"], table["alarm"], gap_s)
    if len(ep):
        t, sc = table["time_s"].to_numpy(), table["score"].to_numpy()
        al, nz = table["alarm"].to_numpy(), table["noisy"].to_numpy()
        ep["duration"] = ep["end"] - ep["start"]
        ep["peak_score"] = [sc[(t >= a) & (t <= b)].max() for a, b in zip(ep.start, ep.end)]
        ep["noisy_share"] = [nz[(t >= a) & (t <= b) & al].mean() for a, b in zip(ep.start, ep.end)]
        ep["noisy"] = ep["noisy_share"] >= 0.5
    else:
        ep["duration"], ep["peak_score"], ep["noisy_share"], ep["noisy"] = [], [], [], []
    dur = len(signal) / fs
    win = rr_windows(table[["record", "time_s"]], {record: dur})
    if len(win):
        win["alarm"] = win[AF_FEATURE] > af_threshold
        af_ep = merge_windows(win, win["alarm"])
    else:
        af_ep = pd.DataFrame(columns=["start", "end", "duration"])
    return Analysis(table, ep[["start", "end", "duration", "n_beats", "peak_score", "noisy_share",
                               "noisy"]], thr,
                    target_per_hour, dur / 3600.0, win, af_ep)


def annotate(result: Analysis, rec) -> Analysis:
    """Attach the reference classes of an annotated ``EcgRecord`` to the beats (for display and
    for ``evaluate_annotated``); detections without an annotation get class X."""
    from ..data import label_detected_peaks
    lab = label_detected_peaks(result.table["sample"].to_numpy(), rec)
    result.table["cls"] = np.where(lab == "", "X", lab)
    return result


def evaluate_annotated(result: Analysis, duration_s: float, gap_s: float = 3.0,
                       tol_s: float = 2.0) -> dict:
    """Episode-level metrics of the alarms against the annotations (needs ``annotate`` first)."""
    from ..stream.episodes import episode_metrics
    t = result.table
    return episode_metrics(t, t["score"].to_numpy(), result.thr, {t["record"].iloc[0]: duration_s},
                           gap_s, tol_s)
