"""Operating characteristics of the irregular-rhythm (AF) warning: ROC, specificity, onset delay.

Window level (30 s windows, positives: at least half of the window is ``(AFIB``; negatives: at
least 90 % normal rhythm; other windows are left out): sensitivity, specificity, the ROC curve,
and the other point of view used in the literature (sensitivity at a given specificity and the
reverse). Onset delay: for every AF interval that does not start at the first sample of the
record, the time from the annotated onset to the END of the first alarmed window that overlaps the
interval (a window can only be judged once it is complete), counting only intervals that are found.
Labels are used only for evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from ..beats import detect_rpeaks
from ..preprocessing import preprocess
from .af import window_labels
from .af_eval import label_groups
from .chunked import chunk_bounds


def rpeak_times(signal, fs: float, record: str, chunk_s: float = 600.0, overlap_s: float = 60.0) -> pd.DataFrame:
    """R-peak times only (no beat features), chunk by chunk like the full pipeline."""
    times = []
    for a, b, lo, hi in chunk_bounds(len(signal), fs, chunk_s, overlap_s):
        y = preprocess(np.asarray(signal[lo:hi], dtype=float), fs)
        p = np.asarray(detect_rpeaks(y, fs)) + lo
        times.append(p[(p >= a) & (p < b)] / fs)
    t = np.concatenate(times) if times else np.array([])
    return pd.DataFrame({"record": record, "time_s": t})


def af_operating_report(windows: pd.DataFrame, rhythms: dict, thr: float, feature: str = "mad_rel",
                        min_len_s: float = 60.0):
    """(summary dict, ROC dataframe, onset table)."""
    w = windows.reset_index(drop=True)
    s = w[feature].to_numpy(dtype=float)
    pos, neg = label_groups(window_labels(w, rhythms))
    m = pos | neg
    y, sc = pos[m], s[m]
    fpr, tpr, th = roc_curve(y, sc)
    roc = pd.DataFrame({"fpr": fpr, "tpr": tpr, "thr": th})
    sens = float((s[pos] > thr).mean())
    spec = float((s[neg] <= thr).mean())
    out = {"af_windows": int(pos.sum()), "normal_windows": int(neg.sum()),
           "auroc": float(roc_auc_score(y, sc)), "thr": thr, "sensitivity": sens,
           "specificity": spec, "accuracy": float(((s[pos] > thr).sum() + (s[neg] <= thr).sum())
                                                   / (pos.sum() + neg.sum()))}
    for sp in (0.90, 0.95, 0.99):
        out[f"sens_at_spec_{int(sp * 100)}"] = float(tpr[fpr <= 1 - sp].max())
    for se in (0.90, 0.95):
        out[f"spec_at_sens_{int(se * 100)}"] = float(1 - fpr[tpr >= se].min())
    rows = []
    for rec, iv in rhythms.items():
        sub = w[w.record == rec]
        alarm = sub[feature].to_numpy() > thr
        st, en = sub.start.to_numpy(), sub.end.to_numpy()
        for r in iv[(iv.rhythm == "(AFIB") & (iv.end_s - iv.start_s >= min_len_s)].itertuples():
            hit = alarm & (en > r.start_s) & (st < r.end_s)
            first = float(en[hit].min() - r.start_s) if hit.any() else np.nan
            rows.append({"record": rec, "onset_s": r.start_s, "end_s": r.end_s,
                         "length_s": r.end_s - r.start_s, "found": bool(hit.any()),
                         "delay_s": first, "from_start": r.start_s <= 1.0})
    on = pd.DataFrame(rows, columns=["record", "onset_s", "end_s", "length_s", "found", "delay_s",
                                     "from_start"])
    real = on[~on.from_start & on.found]
    out["onsets"] = int((~on.from_start).sum()) if len(on) else 0
    out["onset_delay_median_s"] = float(real.delay_s.median()) if len(real) else np.nan
    out["onset_delay_p90_s"] = float(real.delay_s.quantile(0.9)) if len(real) else np.nan
    out["onset_found_within_60s"] = float((real.delay_s <= 60).mean()) if len(real) else np.nan
    return out, roc, on
