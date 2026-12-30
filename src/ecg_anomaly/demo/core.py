"""Demo core: fit a detector for a chosen sparsity transform, run it on a recording, list alarms.

Everything the Streamlit app and ``scripts/detect.py`` do lives here (no Streamlit import), so it
is testable. The model is the one chosen in the project: hand features, per-patient causal
normalisation (previous 300 beats, usable on a live stream), Isolation Forest, one pooled
threshold. The ``transform`` only changes which sparsity features (DCT / DFT / Haar / db2) enter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from ..evaluation.experiment import make_variants
from ..features import FEATURE_SETS, feature_set_for
from ..features.dataset import ensure_sparsity_columns
from ..features.normalize import ABSOLUTE_COLS, per_record_normalize
from ..models import BaselineScorer
from ..preprocessing import preprocess
from ..stream import process_signal_chunked
from ..stream.af import AF_FEATURE, AF_THRESHOLD, merge_windows, rr_windows
from ..stream.calibration import oof_scores
from ..stream.gaps import fill_gaps, plan, unreliable
from .deep import DeepDetector, cut
from ..stream.noise_warning import stretches_to_check, window_flags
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
MODEL_FS = 250.0        # the detector was fitted and evaluated on signals at this rate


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
    skipped: list = field(default_factory=list)  # (start_s, end_s) not analysed: missing samples
    filled_s: float = 0.0                        # short dropouts bridged by interpolation, seconds
    check_signal: list = field(default_factory=list)  # (start_s, end_s) possibly unreadable: a hint only

    @property
    def analysed_s(self) -> float:
        return max(self.hours * 3600.0 - sum(b - a for a, b in self.skipped), 0.0)

    @property
    def episodes_per_hour(self) -> float:
        h = self.analysed_s / 3600.0
        return len(self.episodes) / h if h else float("nan")


def fit_detector(dev: pd.DataFrame, dev_durations: dict, transform: str = "dct", n_seeds: int = 5,
                 oof: bool = True, k: int = 5, n_estimators: int = 200, n_grid: int = 80,
                 gap_s: float = 3.0, tol_s: float = 2.0) -> Detector:
    """Fit on development beats (no labels used) and build the threshold table.

    The score is the mean of ``n_seeds`` Isolation Forests. With ``oof=True`` the threshold table
    comes from patient-wise out-of-fold scores (every development patient scored by a model that
    never saw it); with ``oof=False`` from the in-sample scores (faster, but optimistic). The rate
    does not carry over to new databases: in the evaluation it was 1.4-28 per hour at 10.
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


def _outside(episodes: pd.DataFrame, skipped: list) -> pd.DataFrame:
    """Cut the parts without a reliable signal out of the irregular-rhythm episodes."""
    rows = []
    for start, end in zip(episodes["start"], episodes["end"]):
        for u, v in sorted(skipped):
            if v <= start or u >= end:
                continue
            if u > start:
                rows.append((start, u))
            start = v
        if end > start:
            rows.append((start, end))
    out = pd.DataFrame(rows, columns=["start", "end"], dtype=float)
    out["duration"] = out["end"] - out["start"]
    return out


def analyze(det: Detector, signal, fs: float, target_per_hour: float = 10.0,
            thr: float | None = None, record: str = "rec", chunk_s: float = 600.0,
            overlap_s: float = 60.0, gap_s: float = 3.0, labels: pd.Series | None = None,
            af_threshold: float = AF_THRESHOLD) -> Analysis:
    """Beats, scores and alarm episodes of one recording (processed chunk by chunk).

    ``thr`` overrides the threshold chosen for ``target_per_hour``. ``labels`` (optional, beat
    classes aligned to ``table['sample']`` by the caller) are only attached for display.
    """
    raw = np.asarray(signal, dtype=float)
    total_s, input_fs = len(raw) / fs, fs
    bad = unreliable(raw, fs)
    x = fill_gaps(raw, bad)
    if abs(fs - MODEL_FS) > 1e-9:                       # bring every recording to the model's rate
        ratio = Fraction(MODEL_FS / fs).limit_denominator(1000)
        x = resample_poly(x, ratio.numerator, ratio.denominator)
        bad = bad[np.minimum((np.arange(len(x)) * fs / MODEL_FS).astype(int), len(bad) - 1)]
        fs = MODEL_FS
    segments, holes, n_filled = plan(bad, fs)
    deep = isinstance(det, DeepDetector)                # the research mode also needs the waveform
    waves = []
    skipped = [(a / fs, b / fs) for a, b in holes]
    parts = []
    for k, (a, b) in enumerate(segments):
        part, beats = process_signal_chunked(x[a:b], fs, chunk_s, overlap_s, record=record,
                                             keep_beats=deep)
        if len(part):
            if deep:
                part = ensure_sparsity_columns(part, beats)
            part["sample"] += a
            part["time_s"] = part["sample"] / fs
            keep = np.ones(len(part), dtype=bool)
            for u, v in holes:                        # no beats where the signal is unreliable
                keep &= ~((part["sample"] >= u) & (part["sample"] < v)).to_numpy()
            part = part[keep].reset_index(drop=True)
        if len(part) and deep:
            waves.append(cut(preprocess(x[a:b], fs), part["sample"].to_numpy() - a)[0])
        if len(part):
            part["segment"] = k
            parts.append(part)
    if not parts:
        table = pd.DataFrame(columns=["record", "sample", "time_s", "score", "alarm", "noisy"])
        table = table.astype({"sample": int, "time_s": float, "score": float, "alarm": bool,
                              "noisy": bool})
        empty = pd.DataFrame(columns=["start", "end", "duration", "n_beats", "peak_score",
                                      "noisy_share", "noisy"])
        return Analysis(table, empty, np.nan, target_per_hour, total_s / 3600.0,
                        None, pd.DataFrame(columns=["start", "end", "duration"]), skipped,
                        n_filled / fs)
    table = pd.concat(parts, ignore_index=True)
    segment = table.pop("segment").to_numpy()
    normed = per_record_normalize(table, ABSOLUTE_COLS, window=WINDOW)
    if deep:
        table["score"] = det.score(table, normed, np.concatenate(waves))
    else:
        X = normed[det.cols].to_numpy()
        table["score"] = np.mean([m.score(X) for m in det.models], axis=0)
    thr = threshold_for(det, target_per_hour) if thr is None else float(thr)
    table["alarm"] = table["score"] > thr
    if labels is not None:
        table["cls"] = labels.to_numpy()
    noisy = np.zeros(len(table), dtype=bool)
    for k in np.unique(segment):                       # quality is judged inside each segment
        (a, b), m = segments[k], segment == k
        q = beat_quality(x[a:b], fs, table["sample"].to_numpy()[m] - a)
        noisy[m] = ((q["noise_ratio"] > NOISY_RATIO) | q["bad"]).to_numpy()
    table["noisy"] = noisy
    ep = pd.concat([alarm_episodes(table["time_s"][segment == k], table["alarm"][segment == k], gap_s)
                    for k in np.unique(segment)], ignore_index=True)   # never across a long dropout
    if len(ep):
        t, sc = table["time_s"].to_numpy(), table["score"].to_numpy()
        al, nz = table["alarm"].to_numpy(), table["noisy"].to_numpy()
        ep["duration"] = ep["end"] - ep["start"]
        ep["peak_score"] = [sc[(t >= a) & (t <= b)].max() for a, b in zip(ep.start, ep.end)]
        ep["noisy_share"] = [nz[(t >= a) & (t <= b) & al].mean() for a, b in zip(ep.start, ep.end)]
        ep["noisy"] = ep["noisy_share"] >= 0.5
    else:
        ep["duration"], ep["peak_score"], ep["noisy_share"], ep["noisy"] = [], [], [], []
    if input_fs != fs:                                  # beat positions in the uploaded signal
        table["sample"] = np.minimum((table["time_s"] * input_fs).round().astype(int), len(raw) - 1)
    check = stretches_to_check(window_flags(x, fs, bad), total_s)
    dur = total_s
    win = rr_windows(table[["record", "time_s"]], {record: dur})
    if len(win):
        win["alarm"] = win[AF_FEATURE] > af_threshold
        af_ep = _outside(merge_windows(win, win["alarm"]), skipped)   # a 30 s window can reach into a hole
    else:
        af_ep = pd.DataFrame(columns=["start", "end", "duration"])
    return Analysis(table, ep[["start", "end", "duration", "n_beats", "peak_score", "noisy_share",
                               "noisy"]], thr,
                    target_per_hour, dur / 3600.0, win, af_ep, skipped, n_filled / fs, check)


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
