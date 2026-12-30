"""Rhythm-level detector for irregular rhythms (atrial fibrillation) from the beat times alone.

The beat-level model scores each beat against the patient's own normal, so a rhythm that lasts
most of a recording (fibrillation) becomes that patient's "normal" and is not found. This detector
looks at the irregularity of the RR intervals in a sliding window and judges it on ABSOLUTE scale
(no per-record normalisation): fibrillation is "irregularly irregular" for every patient.

Window features (win_s = 30 s by default; all dimensionless): ``cv`` (std / mean RR),
``rmssd_rel`` (RMSSD / mean RR), ``mad_rel`` (MAD of the RR differences / median RR),
``pnn_rel`` (share of RR differences above 10 % of the median RR), ``tpr`` (turning point ratio),
``sampen`` (sample entropy), ``sd_ratio`` (Poincare SD1 / SD2) and the heart rate. An
Isolation Forest fitted without labels on the development windows gives one score; single features
are kept as transparent baselines. Ectopic beats also disturb the RR series, so they are the main
source of false alarms (reported separately by the evaluation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["cv", "rmssd_rel", "mad_rel", "pnn_rel", "tpr", "sampen", "sd_ratio", "hr"]


def sample_entropy(x, m: int = 2, r_frac: float = 0.2) -> float:
    """Sample entropy of a short series (tolerance ``r_frac`` x std). Capped when no matches."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    r = r_frac * x.std()
    if n <= m + 2 or r <= 0:
        return 0.0

    def pairs(mm):
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)[: n - m]
        d = np.abs(emb[:, None, :] - emb[None, :, :]).max(axis=2)
        return int(((d <= r).sum() - len(emb)) // 2)         # unordered pairs, no self matches

    b, a = pairs(m), pairs(m + 1)
    if b == 0:
        return float(np.log((n - m) * (n - m - 1) / 2))      # nothing matches: maximal entropy
    return float(-np.log(max(a, 1) / b))                     # a = 0 counts as one match


def window_features(rr) -> dict:
    """RR-irregularity features of one window of RR intervals [s]."""
    rr = np.asarray(rr, dtype=float)
    d = np.diff(rr)
    med, mean = np.median(rr), rr.mean()
    turn = ((rr[1:-1] - rr[:-2]) * (rr[1:-1] - rr[2:]) > 0).mean() if len(rr) > 2 else 0.0
    sd1 = np.std(d) / np.sqrt(2)
    sd2 = np.sqrt(max(2 * np.var(rr) - 0.5 * np.var(d), 1e-12))
    return {"cv": rr.std() / mean, "rmssd_rel": np.sqrt(np.mean(d ** 2)) / mean,
            "mad_rel": np.median(np.abs(d - np.median(d))) / med,
            "pnn_rel": float(np.mean(np.abs(d) > 0.1 * med)), "tpr": float(turn),
            "sampen": sample_entropy(rr), "sd_ratio": float(sd1 / sd2), "hr": 60.0 / mean}


def rr_windows(table: pd.DataFrame, durations: dict, win_s: float = 30.0, step_s: float = 5.0,
               min_beats: int = 15, max_gap_s: float = 3.0) -> pd.DataFrame:
    """Sliding-window features of every record. ``table`` needs ``record`` and ``time_s``.

    Windows with fewer than ``min_beats`` beats or an RR gap above ``max_gap_s`` (dropout) are
    skipped. Columns: record, start, end, n_beats, + ``FEATURES``.
    """
    rows = []
    for rec, sub in table.groupby("record", sort=False):
        t = np.sort(sub["time_s"].to_numpy())
        for start in np.arange(0.0, durations[rec] - win_s + 1e-9, step_s):
            i, j = np.searchsorted(t, [start, start + win_s])
            if j - i < min_beats:
                continue
            rr = np.diff(t[i:j])
            if rr.max() > max_gap_s:
                continue
            rows.append({"record": rec, "start": start, "end": start + win_s, "n_beats": j - i,
                         **window_features(rr)})
    return pd.DataFrame(rows, columns=["record", "start", "end", "n_beats", *FEATURES])


def window_labels(windows: pd.DataFrame, rhythms: dict) -> pd.DataFrame:
    """Share of every window covered by atrial fibrillation (``(AFIB``), flutter (``(AFL``),
    another abnormal rhythm, or normal rhythm (``(N``, ``(P``, ``(SBR``). For evaluation only."""
    from .rhythm import NORMAL_RHYTHMS
    out = {k: np.zeros(len(windows)) for k in ("frac_af", "frac_afl", "frac_other", "frac_normal")}
    s, e = windows["start"].to_numpy(), windows["end"].to_numpy()
    rec = windows["record"].to_numpy()
    for r in np.unique(rec):
        m = np.flatnonzero(rec == r)
        for iv in rhythms.get(r, pd.DataFrame(columns=["start_s", "end_s", "rhythm"])).itertuples():
            ov = np.clip(np.minimum(e[m], iv.end_s) - np.maximum(s[m], iv.start_s), 0, None) / (e[m] - s[m])
            key = ("frac_af" if iv.rhythm == "(AFIB" else "frac_afl" if iv.rhythm == "(AFL"
                   else "frac_normal" if iv.rhythm in NORMAL_RHYTHMS else "frac_other")
            out[key][m] += ov
    return pd.DataFrame(out, index=windows.index)


AF_FEATURE = "mad_rel"
AF_THRESHOLD = 0.084    # chosen on the development records (MIT-BIH DS1, out-of-fold) for about
                        # 2 false alarm episodes per hour; see scripts/research/phase14_af.py


def merge_windows(windows: pd.DataFrame, alarm) -> pd.DataFrame:
    """Merge alarmed windows of ONE record that touch or overlap into episodes (start, end)."""
    w = windows[np.asarray(alarm, dtype=bool)].sort_values("start")
    rows, cur = [], None
    for a, b in zip(w["start"], w["end"]):
        if cur is not None and a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            if cur is not None:
                rows.append(tuple(cur))
            cur = [a, b]
    if cur is not None:
        rows.append(tuple(cur))
    out = pd.DataFrame(rows, columns=["start", "end"])
    out["duration"] = out["end"] - out["start"]
    return out
