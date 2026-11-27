"""Evaluation of the rhythm-level (RR irregularity) detector against rhythm annotations.

Window labels: positive = at least half of the window is atrial fibrillation (``(AFIB``);
negative = at least 90 % normal rhythm; windows in between (flutter, bigeminy, ...) are neither.
An alarm episode (alarm windows merged when they touch or overlap) is sorted into AF / flutter,
another abnormal rhythm, or false. The threshold is fixed on the DEVELOPMENT records (out-of-fold
scores) for a wanted number of false episodes per hour and then applied unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..models import BaselineScorer
from .af import FEATURES, window_labels
from .calibration import oof_scores
from .rhythm import NORMAL_RHYTHMS

BASELINES = ["cv", "rmssd_rel", "mad_rel", "pnn_rel", "tpr", "sampen"]


def label_groups(lab: pd.DataFrame):
    pos = (lab["frac_af"] >= 0.5).to_numpy()
    neg = (lab["frac_normal"] >= 0.9).to_numpy()
    return pos, neg


def alarm_episodes_af(windows: pd.DataFrame, score, thr: float, rhythms: dict,
                      tol_s: float = 0.0) -> pd.DataFrame:
    """Merge alarm windows per record and classify the episodes."""
    rows = []
    w = windows.reset_index(drop=True)
    alarm = np.asarray(score, dtype=float) > thr
    for rec, idx in w.groupby("record", sort=False).indices.items():
        idx = np.asarray(idx)[alarm[np.asarray(idx)]]
        if not len(idx):
            continue
        s, e = w["start"].to_numpy()[idx], w["end"].to_numpy()[idx]
        order = np.argsort(s)
        s, e = s[order], e[order]
        cur_s, cur_e = s[0], e[0]
        groups = []
        for a, b in zip(s[1:], e[1:]):
            if a <= cur_e:
                cur_e = max(cur_e, b)
            else:
                groups.append((cur_s, cur_e))
                cur_s, cur_e = a, b
        groups.append((cur_s, cur_e))
        rh = rhythms.get(rec, pd.DataFrame(columns=["start_s", "end_s", "rhythm"]))
        for a, b in groups:
            hit = rh[(rh.start_s < b + tol_s) & (rh.end_s > a - tol_s)]
            kinds = set(hit.rhythm)
            cat = ("AF / flutter" if kinds & {"(AFIB", "(AFL"} else
                   "other rhythm" if kinds - set(NORMAL_RHYTHMS) else "false")
            rows.append({"record": rec, "start": a, "end": b, "category": cat})
    return pd.DataFrame(rows, columns=["record", "start", "end", "category"])


def af_interval_sensitivity(windows: pd.DataFrame, score, thr: float, rhythms: dict,
                            min_len_s: float = 30.0) -> tuple[int, int]:
    """(detected, total) AF intervals of at least ``min_len_s`` with an alarm window inside."""
    w = windows.reset_index(drop=True)
    alarm = np.asarray(score, dtype=float) > thr
    centre = ((w["start"] + w["end"]) / 2).to_numpy()
    det = tot = 0
    for rec, iv in rhythms.items():
        m = (w["record"] == rec).to_numpy() & alarm
        for r in iv[(iv.rhythm == "(AFIB") & (iv.end_s - iv.start_s >= min_len_s)].itertuples():
            tot += 1
            det += int(((centre[m] >= r.start_s) & (centre[m] < r.end_s)).any())
    return det, tot


def threshold_for_false_rate(windows, score, rhythms, durations, target_per_hour: float,
                             n_grid: int = 80) -> float:
    """Lowest threshold with <= ``target_per_hour`` false alarm episodes per hour."""
    hours = sum(durations[r] for r in windows["record"].unique()) / 3600.0
    s = np.asarray(score, dtype=float)
    grid = np.unique(np.quantile(s, 1 - np.logspace(-3.5, -0.5, n_grid)))[::-1]
    best = grid[0]
    for thr in grid:
        ep = alarm_episodes_af(windows, s, thr, rhythms)
        if (ep.category == "false").sum() / hours <= target_per_hour:
            best = thr
    return float(best)


def evaluate_af(dev: tuple, eval_sets: dict, target_per_hour: float = 2.0, seeds=(0, 1, 2),
                k: int = 5, n_estimators: int = 200, cols=FEATURES) -> pd.DataFrame:
    """``dev`` and every entry of ``eval_sets``: ``(windows, rhythms, durations)``.

    Methods: ``iforest`` (Isolation Forest on all window features, scores of the development
    windows out-of-fold) and single-feature baselines. Returns one row per dataset and method.
    """
    dw, drh, ddur = dev
    dw = dw.reset_index(drop=True)
    Xd = dw[list(cols)].to_numpy()
    models = [BaselineScorer("iforest", seed=sd, n_estimators=n_estimators).fit(Xd) for sd in seeds]
    methods = {"iforest": (oof_scores(Xd, dw["record"].to_numpy(), seeds, k, n_estimators),
                           lambda w: np.mean([m.score(w[list(cols)].to_numpy()) for m in models], axis=0))}
    for b in BASELINES:
        methods[b] = (dw[b].to_numpy(), (lambda b: lambda w: w[b].to_numpy())(b))
    sets = {"development (out-of-fold)": (dw, drh, ddur, None)}
    sets.update({n: (w.reset_index(drop=True), rh, du, 1) for n, (w, rh, du) in eval_sets.items()})
    rows = []
    for name, (w, rh, du, final) in sets.items():
        lab = window_labels(w, rh)
        pos, neg = label_groups(lab)
        hours = sum(du[r] for r in w["record"].unique()) / 3600.0
        for method, (dev_score, scorer) in methods.items():
            s = dev_score if final is None else scorer(w)
            thr = threshold_for_false_rate(dw, dev_score, drh, ddur, target_per_hour)
            m = pos | neg
            auc = roc_auc_score(pos[m], s[m]) if pos.any() and neg.any() else np.nan
            ap = average_precision_score(pos[m], s[m]) if pos.any() and neg.any() else np.nan
            ep = alarm_episodes_af(w, s, thr, rh)
            det, tot = af_interval_sensitivity(w, s, thr, rh)
            rows.append({"dataset": name, "method": method, "af_windows": int(pos.sum()),
                         "normal_windows": int(neg.sum()), "auroc": auc, "auprc": ap,
                         "window_sens": float((s[pos] > thr).mean()) if pos.any() else np.nan,
                         "af_intervals": tot, "af_intervals_detected": det,
                         "af_interval_sens": det / tot if tot else np.nan,
                         "false_per_hour": (ep.category == "false").sum() / hours,
                         "other_rhythm_per_hour": (ep.category == "other rhythm").sum() / hours,
                         "af_episodes_per_hour": (ep.category == "AF / flutter").sum() / hours,
                         "thr": thr})
    return pd.DataFrame(rows)
