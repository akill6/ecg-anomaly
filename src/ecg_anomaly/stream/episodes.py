"""From beat scores to alarms on long recordings: alarm episodes, alarms per hour, latency.

A cardiologist does not want one alarm per beat: a run of 20 abnormal beats is ONE event. Beats
whose score is above the threshold are therefore merged into *alarm episodes* (consecutive alarmed
beats less than ``gap_s`` seconds apart), and the ground truth anomalies (S, V, F beats) are merged
the same way into *true episodes*.

* A true episode is **detected** if an alarmed beat lies inside it (extended by ``tol_s``).
* An alarm episode is **false** if no true anomaly lies inside it (extended by ``tol_s``).
  Alarmed false detections (class X) count as false; paced / unclassifiable beats (Q) are ignored,
  as in the beat-level metrics.
* **Latency** of a detected episode: time from its first anomalous beat to the first alarmed beat
  (0 for a single beat). It is only informative for runs (>= ``run_beats`` beats).

No labels are used to raise alarms, only to score them afterwards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANOMALY = ("S", "V", "F")


def _groups(t: np.ndarray, gap_s: float) -> list[np.ndarray]:
    """Index groups of a sorted time vector split where the gap exceeds ``gap_s``."""
    if len(t) == 0:
        return []
    cut = np.flatnonzero(np.diff(t) > gap_s) + 1
    return np.split(np.arange(len(t)), cut)


def alarm_episodes(time_s, alarm, gap_s: float = 3.0) -> pd.DataFrame:
    """Merge alarmed beats of ONE record into episodes (start, end, n_beats)."""
    t = np.asarray(time_s, dtype=float)[np.asarray(alarm, dtype=bool)]
    g = _groups(t, gap_s)
    return pd.DataFrame({"start": [t[i[0]] for i in g], "end": [t[i[-1]] for i in g],
                         "n_beats": [len(i) for i in g]})


def true_episodes(time_s, cls, gap_s: float = 3.0) -> pd.DataFrame:
    """Merge anomalous beats (S, V, F) of ONE record into true episodes.

    Columns: start, end, n_beats and one boolean column per class (episode contains that class).
    """
    t, c = np.asarray(time_s, dtype=float), np.asarray(cls)
    m = np.isin(c, ANOMALY)
    t, c = t[m], c[m]
    g = _groups(t, gap_s)
    out = {"start": [t[i[0]] for i in g], "end": [t[i[-1]] for i in g],
           "n_beats": [len(i) for i in g]}
    for k in ANOMALY:
        out[k] = [bool((c[i] == k).any()) for i in g]
    return pd.DataFrame(out)


def _count_in(sorted_t: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """How many elements of ``sorted_t`` lie in [lo, hi] (vectorised)."""
    return np.searchsorted(sorted_t, hi, side="right") - np.searchsorted(sorted_t, lo, side="left")


def _prepare(table: pd.DataFrame, gap_s: float) -> list[dict]:
    """Per-record arrays that do not depend on the threshold (sorted by time, Q removed)."""
    recs = []
    for name, idx in table.groupby("record", sort=False).indices.items():
        idx = np.asarray(idx)
        order = idx[np.argsort(table["time_s"].to_numpy()[idx], kind="stable")]
        cls = table["cls"].to_numpy()[order]
        keep = cls != "Q"
        order, cls = order[keep], cls[keep]
        t = table["time_s"].to_numpy()[order]
        recs.append({"record": name, "pos": order, "t": t, "cls": cls,
                     "true": true_episodes(t, cls, gap_s)})
    return recs


def _evaluate(recs: list[dict], score: np.ndarray, thr: float, hours: float, gap_s: float,
              tol_s: float, run_beats: int) -> dict:
    n_true = n_det = n_false = n_alarm_beats = n_false_beats = 0
    det_by = dict.fromkeys(ANOMALY, 0)
    tot_by = dict.fromkeys(ANOMALY, 0)
    lat, lat_run = [], []
    for r in recs:
        s = score[r["pos"]]
        alarm = s > thr
        ep = alarm_episodes(r["t"], alarm, gap_s)
        t_anom = r["t"][np.isin(r["cls"], ANOMALY)]
        n_alarm_beats += int(alarm.sum())
        n_false_beats += int((alarm & ~np.isin(r["cls"], ANOMALY)).sum())
        if len(ep):
            n_false += int((_count_in(t_anom, ep["start"].to_numpy() - tol_s,
                                      ep["end"].to_numpy() + tol_s) == 0).sum())
        te = r["true"]
        if not len(te):
            continue
        ta = r["t"][alarm]
        lo, hi = te["start"].to_numpy() - tol_s, te["end"].to_numpy() + tol_s
        hit = _count_in(ta, lo, hi) > 0
        n_true += len(te)
        n_det += int(hit.sum())
        for k in ANOMALY:
            tot_by[k] += int(te[k].sum())
            det_by[k] += int((te[k].to_numpy() & hit).sum())
        first = ta[np.clip(np.searchsorted(ta, lo, side="left"), 0, max(len(ta) - 1, 0))] if len(ta) else lo
        latency = np.maximum(first - te["start"].to_numpy(), 0.0)
        lat.extend(latency[hit])
        lat_run.extend(latency[hit & (te["n_beats"].to_numpy() >= run_beats)])
    out = {"thr": float(thr), "episodes": n_true, "detected": n_det,
           "sens_episode": n_det / n_true if n_true else np.nan,
           "false_episodes_per_hour": n_false / hours,
           "false_beats_per_hour": n_false_beats / hours,
           "alarm_beats_per_hour": n_alarm_beats / hours,
           "latency_median_s": float(np.median(lat)) if lat else np.nan,
           "latency_run_median_s": float(np.median(lat_run)) if lat_run else np.nan,
           "latency_run_p90_s": float(np.percentile(lat_run, 90)) if lat_run else np.nan,
           "runs_detected": len(lat_run)}
    for k in ANOMALY:
        out[f"sens_episode_{k}"] = det_by[k] / tot_by[k] if tot_by[k] else np.nan
    return out


def _hours(table: pd.DataFrame, durations: dict) -> float:
    return sum(durations[r] for r in table["record"].unique()) / 3600.0


def episode_metrics(table: pd.DataFrame, score, thr: float, durations: dict, gap_s: float = 3.0,
                    tol_s: float = 2.0, run_beats: int = 3) -> dict:
    """Episode-level metrics of the alarms ``score > thr`` (all records pooled).

    ``table`` needs ``record``, ``time_s`` and ``cls``; ``score`` follows its row order.
    """
    recs = _prepare(table.reset_index(drop=True), gap_s)
    return _evaluate(recs, np.asarray(score, dtype=float), thr, _hours(table, durations), gap_s,
                     tol_s, run_beats)


def episode_sweep(table: pd.DataFrame, score, durations: dict, thresholds, gap_s: float = 3.0,
                  tol_s: float = 2.0, run_beats: int = 3) -> pd.DataFrame:
    """``episode_metrics`` for many thresholds (the per-record preparation is done once)."""
    recs = _prepare(table.reset_index(drop=True), gap_s)
    score, hours = np.asarray(score, dtype=float), _hours(table, durations)
    return pd.DataFrame([_evaluate(recs, score, t, hours, gap_s, tol_s, run_beats)
                         for t in thresholds])


def threshold_grid(table: pd.DataFrame, score, n: int = 120) -> np.ndarray:
    """Thresholds (descending) spaced by the rank of the scores of non-anomalous beats."""
    s = np.asarray(score, dtype=float)[~np.isin(table["cls"].to_numpy(), ANOMALY + ("Q",))]
    q = 1.0 - np.logspace(-4.5, -0.3, n)          # top 0.003 % ... top 50 % of the N / X beats
    return np.unique(np.quantile(s, q))[::-1]


def threshold_for_episode_rate(sweep: pd.DataFrame, target_per_hour: float) -> pd.Series:
    """Row of the sweep with the lowest threshold that raises <= ``target_per_hour`` false
    episodes per hour (the most sensitive admissible operating point)."""
    ok = sweep[sweep["false_episodes_per_hour"] <= target_per_hour]
    if ok.empty:
        return sweep.sort_values("thr").iloc[-1]
    return ok.sort_values("thr").iloc[0]
