"""Calibration of the verdict rule on annotated recordings (labels are used ONLY to evaluate).

A recording is cut into units (default 10 min). For every unit the verdict features are computed
exactly as in ``summarize`` (alarm episodes per hour without noisy ones, largest cluster of alarmed
beats, share of irregular rhythm) from ONE analysis of the whole recording, so the normalisation
warm-up is the same as in the app. The truth of a unit: "a specialist should look" =
  * a cluster of at least ``truth_beats`` annotated S, V or F beats (gaps < 30 s), or
  * an annotated abnormal rhythm (not sinus / paced / sinus bradycardia) lasting >= 30 s in the unit.
The rule is "review if rate > R or top cluster >= C or irregular share >= I" (see ``VerdictRule``).
"""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .summary import clusters, summarize

ECT = {"V", "F"}
SUPRA = {"S"}
GRID_RATE = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 1e9)
GRID_CLUSTER = (3, 4, 5, 6, 8, 10, 15, 10**9)
GRID_IRREG = (0.05, 0.10, 0.20, 0.30, 0.50, 1.01)


def slice_result(res, t0: float, t1: float):
    """The part of an ``Analysis`` between t0 and t1 seconds, with what ``summarize`` needs."""
    tab = res.table[(res.table.time_s >= t0) & (res.table.time_s < t1)]
    ep = res.episodes[(res.episodes.start >= t0) & (res.episodes.start < t1)]
    af = res.af_episodes
    if af is not None and len(af):
        af = af[(af.end > t0) & (af.start < t1)].copy()
        af["start"], af["end"] = af.start.clip(lower=t0), af.end.clip(upper=t1)
        af["duration"] = af.end - af.start
    holes = [(max(a, t0), min(b, t1)) for a, b in getattr(res, "skipped", []) if b > t0 and a < t1]
    analysed = (t1 - t0) - sum(b - a for a, b in holes)
    return SimpleNamespace(hours=(t1 - t0) / 3600.0, table=tab, episodes=ep, af_episodes=af,
                           skipped=holes, filled_s=0.0, analysed_s=analysed)


def _has_cluster(times: np.ndarray, gap_s: float, n: int) -> bool:
    if len(times) < n:
        return False
    df = pd.DataFrame({"start": np.sort(times), "end": np.sort(times), "n_beats": 1, "peak_score": 0.0})
    return any(c["beats"] >= n for c in clusters(df, gap_s))


def truth_flags(ann_t: np.ndarray, ann_cls: np.ndarray, rhythms: pd.DataFrame | None, t0: float,
                t1: float, truth_beats: int = 5, gap_s: float = 30.0, rhythm_min_s: float = 30.0) -> dict:
    """Annotation-based truth of one unit (see the module doc)."""
    m = (ann_t >= t0) & (ann_t < t1)
    t, c = np.asarray(ann_t)[m], np.asarray(ann_cls)[m]
    vf = _has_cluster(t[np.isin(c, list(ECT))], gap_s, truth_beats)
    sv = _has_cluster(t[np.isin(c, list(SUPRA))], gap_s, truth_beats)
    anyc = _has_cluster(t[np.isin(c, list(ECT | SUPRA))], gap_s, truth_beats)
    rh = False
    if rhythms is not None and len(rhythms):
        from ..stream.rhythm import abnormal
        ab = abnormal(rhythms)
        dur = (np.minimum(ab.end_s, t1) - np.maximum(ab.start_s, t0)).clip(lower=0)
        rh = bool((dur >= rhythm_min_s).any())
    return {"truth_vf": vf, "truth_s": sv, "truth_rhythm": rh, "truth": bool(vf or sv or anyc or rh)}


def unit_rows(res, ann_t, ann_cls, rhythms, record: str, unit_s: float = 600.0, min_frac: float = 0.8,
              truth_beats: int = 5) -> pd.DataFrame:
    """One row per unit: record, t0, verdict features (from ``summarize``) and the truth flags."""
    total = res.hours * 3600.0
    rows = []
    t0 = 0.0
    while t0 < total:
        t1 = min(t0 + unit_s, total)
        if t1 - t0 >= min_frac * unit_s:
            st = summarize(slice_result(res, t0, t1)).stats
            rows.append({"record": record, "t0": t0, "rate": st["rate_per_hour"], "top": st["top_cluster_beats"],
                         "irreg": st["irregular_share"], "noisy": st["noisy_share"], "beats": st["beats"],
                         **truth_flags(ann_t, ann_cls, rhythms, t0, t1, truth_beats)})
        t0 += unit_s
    return pd.DataFrame(rows)


def predict(rows: pd.DataFrame, rate: float, cluster: int, irreg: float) -> np.ndarray:
    return ((rows.rate > rate) | (rows.top >= cluster) | (rows.irreg >= irreg)).to_numpy()


def metrics(rows: pd.DataFrame, pred: np.ndarray) -> dict:
    y = rows.truth.to_numpy(dtype=bool)
    tp, fn, fp, tn = int((pred & y).sum()), int((~pred & y).sum()), int((pred & ~y).sum()), int((~pred & ~y).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    out = {"units": len(rows), "positive": int(y.sum()), "negative": int((~y).sum()), "sens": sens, "spec": spec,
           "ppv": tp / (tp + fp) if tp + fp else float("nan"),
           "balanced": np.nanmean([sens, spec]), "review_share": float(pred.mean()) if len(pred) else float("nan")}
    for k in ("truth_vf", "truth_s", "truth_rhythm"):
        z = rows[k].to_numpy(dtype=bool)
        out["sens_" + k[6:]] = float(pred[z].mean()) if z.any() else float("nan")
    return out


def grid_search(rows: pd.DataFrame) -> pd.DataFrame:
    """All rules of the grid with their metrics on ``rows``, best first (balanced accuracy, then specificity)."""
    out = []
    for r, c, i in product(GRID_RATE, GRID_CLUSTER, GRID_IRREG):
        out.append({"rate": r, "cluster": c, "irreg": i, **metrics(rows, predict(rows, r, c, i))})
    g = pd.DataFrame(out)
    return g.sort_values(["balanced", "spec", "rate", "cluster"], ascending=[False, False, False, False]).reset_index(drop=True)


def per_record(rows: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    d = rows[["record", "truth"]].copy()
    d["pred"] = pred
    g = d.groupby("record").agg(units=("truth", "size"), truth_units=("truth", "sum"), review_units=("pred", "sum"))
    g["agree"] = d.assign(ok=d.truth == d.pred).groupby("record").ok.mean()
    return g.reset_index()
