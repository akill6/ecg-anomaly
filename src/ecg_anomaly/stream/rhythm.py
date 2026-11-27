"""Rhythm-level view of the alarms: are the "false" alarms really abnormal rhythms?

The beat labels of PhysioNet records mark single beats; episodes of atrial fibrillation, flutter,
tachycardia, bigeminy, ... are marked separately as RHYTHM annotations (symbol ``+`` with a note
such as ``(AFIB``). In fibrillation every beat is labelled N, so an alarm there counts as false in
the beat-level metrics although the rhythm is a real arrhythmia. This module reads the rhythm
annotations and sorts every alarm episode into

* ``beat anomaly``: an anomalous beat (S, V, F) lies inside (as in the step-5 metrics),
* ``abnormal rhythm``: no anomalous beat, but the episode overlaps an abnormal rhythm interval,
* ``false``: neither.

Rhythms counted as normal: ``(N`` (sinus), ``(P`` (paced), ``(SBR`` (sinus bradycardia); change
``NORMAL_RHYTHMS`` to taste. Labels are used only to evaluate, never to raise alarms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .episodes import ANOMALY, alarm_episodes

NORMAL_RHYTHMS = ("(N", "(P", "(SBR")


def rhythm_intervals(samples, notes, fs: float, n_samples: int) -> pd.DataFrame:
    """Intervals ``start_s, end_s, rhythm`` from the rhythm-change annotations of one record.

    ``samples`` / ``notes``: position and note of every ``+`` annotation (sorted). Each rhythm lasts
    until the next change (or the end of the record); before the first note the rhythm is ``(N``.
    """
    samples = np.asarray(samples, dtype=float)
    notes = [str(n).strip("\x00").strip() for n in notes]
    starts = np.r_[0.0, samples] / fs
    names = ["(N"] + notes
    ends = np.r_[starts[1:], n_samples / fs]
    keep = ends > starts
    return pd.DataFrame({"start_s": starts[keep], "end_s": ends[keep],
                         "rhythm": np.array(names, dtype=object)[keep]})


def load_rhythms(name: str, data_dir) -> pd.DataFrame:
    """Rhythm intervals of one PhysioNet record (needs the .atr file)."""
    import wfdb
    path = str(Path(data_dir) / name)
    head = wfdb.rdheader(path)
    ann = wfdb.rdann(path, "atr")
    sym = np.asarray(ann.symbol)
    m = sym == "+"
    notes = np.asarray(ann.aux_note, dtype=object)[m]
    return rhythm_intervals(np.asarray(ann.sample)[m], notes, float(head.fs), int(head.sig_len))


def abnormal(rhythms: pd.DataFrame, normal=NORMAL_RHYTHMS) -> pd.DataFrame:
    return rhythms[~rhythms["rhythm"].isin(normal)].reset_index(drop=True)


def _overlap(start, end, iv: pd.DataFrame, tol: float):
    """Index of the first interval overlapping [start - tol, end + tol], or -1."""
    if iv.empty:
        return -1
    hit = np.flatnonzero((iv.start_s.to_numpy() <= end + tol) & (iv.end_s.to_numpy() >= start - tol))
    return int(hit[0]) if len(hit) else -1


def classify_alarm_episodes(table: pd.DataFrame, score, thr: float, rhythms: dict,
                            gap_s: float = 3.0, tol_s: float = 2.0,
                            normal=NORMAL_RHYTHMS) -> pd.DataFrame:
    """Every alarm episode with its category. ``rhythms``: record -> rhythm intervals."""
    table = table.reset_index(drop=True)
    score = np.asarray(score, dtype=float)
    rows = []
    for rec, idx in table.groupby("record", sort=False).indices.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(table["time_s"].to_numpy()[idx], kind="stable")]
        keep = table["cls"].to_numpy()[idx] != "Q"
        idx = idx[keep]
        t = table["time_s"].to_numpy()[idx]
        ep = alarm_episodes(t, score[idx] > thr, gap_s)
        t_anom = np.sort(t[np.isin(table["cls"].to_numpy()[idx], ANOMALY)])
        ab = abnormal(rhythms.get(rec, pd.DataFrame(columns=["start_s", "end_s", "rhythm"])), normal)
        for e in ep.itertuples():
            has_beat = np.searchsorted(t_anom, e.end + tol_s, "right") - \
                np.searchsorted(t_anom, e.start - tol_s, "left") > 0
            k = _overlap(e.start, e.end, ab, tol_s)
            cat = "beat anomaly" if has_beat else ("abnormal rhythm" if k >= 0 else "false")
            rows.append({"record": rec, "start": e.start, "end": e.end, "n_beats": e.n_beats,
                         "category": cat, "rhythm": ab.rhythm.iloc[k] if k >= 0 else ""})
    return pd.DataFrame(rows, columns=["record", "start", "end", "n_beats", "category", "rhythm"])


def rhythm_coverage(table: pd.DataFrame, score, thr: float, rhythms: dict, min_len_s: float = 10.0,
                    normal=NORMAL_RHYTHMS) -> pd.DataFrame:
    """Per abnormal rhythm interval (>= ``min_len_s``): share of its beats that alarm, compared
    with the share of alarmed beats in the same record's normal rhythm."""
    table = table.reset_index(drop=True)
    alarm = np.asarray(score, dtype=float) > thr
    rows = []
    for rec, idx in table.groupby("record", sort=False).indices.items():
        rh = rhythms.get(rec)
        if rh is None:
            continue
        idx = np.asarray(idx)
        t, a = table["time_s"].to_numpy()[idx], alarm[idx]
        is_ab = np.zeros(len(t), dtype=bool)
        ab = abnormal(rh, normal)
        for iv in ab.itertuples():
            is_ab |= (t >= iv.start_s) & (t < iv.end_s)
        base = float(a[~is_ab].mean()) if (~is_ab).any() else np.nan
        for iv in ab.itertuples():
            if iv.end_s - iv.start_s < min_len_s:
                continue
            m = (t >= iv.start_s) & (t < iv.end_s)
            if m.sum() < 5:
                continue
            rows.append({"record": rec, "rhythm": iv.rhythm, "start_s": iv.start_s,
                         "duration_s": iv.end_s - iv.start_s, "beats": int(m.sum()),
                         "alarm_share": float(a[m].mean()), "alarm_share_normal_rhythm": base})
    return pd.DataFrame(rows, columns=["record", "rhythm", "start_s", "duration_s", "beats",
                                       "alarm_share", "alarm_share_normal_rhythm"])
