"""Evaluation on a database that was never used in the project (pooled over records).

Nothing is fitted or chosen here: the detector, the alarm threshold and the AF threshold are fixed
beforehand and only applied. Input of the pooling functions are per-record results made by
``process_record`` (kept small so that long recordings fit in memory).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .af import AF_FEATURE, AF_THRESHOLD, window_labels
from .af_eval import af_interval_sensitivity, alarm_episodes_af, label_groups
from .episodes import episode_metrics


def process_record(det, signal, fs: float, name: str, thr: float, beats: dict | None,
                   rhythms: pd.DataFrame | None) -> dict:
    """Run the fixed detector on one recording.

    ``beats``: ``{"ann_samples": ..., "ann_symbols": ...}`` or None when the record has no beat
    annotations. ``rhythms``: rhythm intervals (``load_rhythms``) or None.
    """
    from ..data import EcgRecord
    from ..demo import analyze, annotate, evaluate_annotated

    res = analyze(det, signal, fs, thr=thr, record=name)
    dur = len(signal) / fs
    out = {"name": name, "duration_s": dur, "n_beats": len(res.table), "thr": thr,
           "af_windows": res.af_windows, "rhythms": rhythms}
    if beats is not None and len(res.table):
        rec = EcgRecord(name, fs, signal, "", np.asarray(beats["ann_samples"]),
                        np.asarray(beats["ann_symbols"]))
        res = annotate(res, rec)
        out["metrics"] = evaluate_annotated(res, dur)
        out["table"] = res.table[["record", "time_s", "cls", "score"]].copy()
    return out


def pool_beats(results: list[dict], thr: float, gap_s: float = 3.0, tol_s: float = 2.0):
    """(per-record table, pooled metrics dict) of the beat / episode evaluation."""
    rs = [r for r in results if "table" in r]
    if not rs:
        return pd.DataFrame(), {}
    per = pd.DataFrame([{"record": r["name"], "hours": r["duration_s"] / 3600.0, **r["metrics"]}
                        for r in rs])
    table = pd.concat([r["table"] for r in rs], ignore_index=True)
    dur = {r["name"]: r["duration_s"] for r in rs}
    pooled = episode_metrics(table, table["score"].to_numpy(), thr, dur, gap_s, tol_s)
    return per, pooled


def pool_af(results: list[dict], threshold: float = AF_THRESHOLD, feature: str = AF_FEATURE):
    """(per-record table, pooled metrics dict) of the AF / irregular-rhythm detector."""
    rs = [r for r in results if r.get("af_windows") is not None and len(r["af_windows"])
          and r.get("rhythms") is not None]
    if not rs:
        return pd.DataFrame(), {}
    rows = []
    for r in rs:
        rows.append(_af_metrics(r["af_windows"].reset_index(drop=True), {r["name"]: r["rhythms"]},
                                r["duration_s"] / 3600.0, threshold, feature, r["name"]))
    w = pd.concat([r["af_windows"] for r in rs], ignore_index=True)
    rh = {r["name"]: r["rhythms"] for r in rs}
    hours = sum(r["duration_s"] for r in rs) / 3600.0
    return pd.DataFrame(rows), _af_metrics(w, rh, hours, threshold, feature, "pooled")


def _af_metrics(w: pd.DataFrame, rhythms: dict, hours: float, thr: float, feature: str,
                label: str) -> dict:
    s = w[feature].to_numpy(dtype=float)
    pos, neg = label_groups(window_labels(w, rhythms))
    m = pos | neg
    ok = pos.any() and neg.any()
    ep = alarm_episodes_af(w, s, thr, rhythms)
    det, tot = af_interval_sensitivity(w, s, thr, rhythms)
    return {"record": label, "hours": hours, "af_windows": int(pos.sum()),
            "normal_windows": int(neg.sum()),
            "auroc": roc_auc_score(pos[m], s[m]) if ok else np.nan,
            "auprc": average_precision_score(pos[m], s[m]) if ok else np.nan,
            "window_sens": float((s[pos] > thr).mean()) if pos.any() else np.nan,
            "af_intervals": tot, "af_intervals_detected": det,
            "false_per_hour": (ep.category == "false").sum() / hours if hours else np.nan,
            "other_rhythm_per_hour": (ep.category == "other rhythm").sum() / hours if hours else np.nan,
            "af_episodes_per_hour": (ep.category == "AF / flutter").sum() / hours if hours else np.nan,
            "thr": thr}
