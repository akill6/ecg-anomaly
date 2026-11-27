"""Threshold strategies for alarms: one global threshold vs per-record adaptation.

* ``raw``: the model score as it is, one pooled threshold for all records.
* ``burnin``: LIVE-capable. Each record's scores are standardised with the median / IQR of its
  own first ``burn_s`` seconds, then one pooled threshold is used.
* ``rank``: OFFLINE reference. Each record's scores are replaced by their percentile inside the
  record, so every record gets the same fraction of alarmed beats (an equal alarm budget). It
  needs the whole record, so it cannot run on a live stream.

All methods are evaluated on the beats after the burn-in only, for a fair comparison. No labels
are used by any method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import fit_score, make_variants
from .episodes import (
    episode_metrics,
    episode_sweep,
    threshold_for_episode_rate,
    threshold_grid,
)

METHODS = ("raw", "burnin", "rank")


def burnin_z(table: pd.DataFrame, score, burn_s: float) -> np.ndarray:
    """Score minus the median of the record's first ``burn_s`` seconds, divided by their IQR."""
    s = np.asarray(score, dtype=float)
    out = np.empty_like(s)
    t = table["time_s"].to_numpy()
    for _, idx in table.groupby("record", sort=False).indices.items():
        idx = np.asarray(idx)
        ref = s[idx][t[idx] < burn_s]
        if len(ref) < 20:                       # too little context: use what the record has
            ref = s[idx][np.argsort(t[idx])[:20]]
        q1, med, q3 = np.percentile(ref, [25, 50, 75])
        out[idx] = (s[idx] - med) / max(q3 - q1, 1e-9)
    return out


def record_rank(table: pd.DataFrame, score) -> np.ndarray:
    """Percentile (0, 1] of every beat's score inside its own record."""
    return pd.Series(np.asarray(score, dtype=float)).groupby(table["record"].to_numpy()) \
        .rank(pct=True, method="first").to_numpy()


def apply_method(table: pd.DataFrame, score, method: str, burn_s: float) -> np.ndarray:
    if method == "raw":
        return np.asarray(score, dtype=float)
    if method == "burnin":
        return burnin_z(table, score, burn_s)
    if method == "rank":
        return record_rank(table, score)
    raise ValueError(f"unknown method {method!r}")


def _after_burn(table: pd.DataFrame, durations: dict, burn_s: float):
    keep = (table["time_s"].to_numpy() >= burn_s)
    dur = {r: max(durations[r] - burn_s, 1.0) for r in table["record"].unique()}
    return keep, dur


def evaluate_thresholds(dev: pd.DataFrame, dev_durations: dict, eval_sets: dict,
                        norm: str = "patient-abs-causal", methods=METHODS, burn_min: float = 5.0,
                        targets=(2, 10, 30), features: str = "all", gap_s: float = 3.0,
                        tol_s: float = 2.0, n_estimators: int = 200, seed: int = 0,
                        n_grid: int = 120, log=print):
    """Compare threshold strategies. Returns ``(summary, curves, records)``.

    ``summary`` per dataset / method / target: the best operating point on the evaluation set
    ("oracle", comparable) and the "transfer" point whose threshold was fixed on the development
    beats (in-sample) and applied unchanged: false episodes per hour actually obtained, episode
    sensitivity, and how unevenly the false alarms fall on the records (share of records above
    3 x the target; 90th percentile of per-record false episodes per hour).
    """
    burn_s = burn_min * 60.0
    tr = make_variants(dev, [norm])[norm]
    evs = {n: make_variants(t, [norm])[norm] for n, (t, _) in eval_sets.items()}
    s_dev, outs = fit_score("iforest", features, tr, list(evs.values()), seed, n_estimators)
    log(f"model fitted on {len(dev)} development beats; burn-in {burn_min:g} min")
    keep_d, dur_d = _after_burn(dev, dev_durations, burn_s)
    dev_k = dev[keep_d].reset_index(drop=True)
    summary, curves, records = [], [], []
    for method in methods:
        zd = apply_method(dev, s_dev, method, burn_s)[keep_d]
        dsw = episode_sweep(dev_k, zd, dur_d, threshold_grid(dev_k, zd, n_grid), gap_s, tol_s)
        for (name, (table, dur)), s in zip(eval_sets.items(), outs):
            table = table.reset_index(drop=True)
            keep, dur_k = _after_burn(table, dur, burn_s)
            tk = table[keep].reset_index(drop=True)
            z = apply_method(table, s, method, burn_s)[keep]
            sw = episode_sweep(tk, z, dur_k, threshold_grid(tk, z, n_grid), gap_s, tol_s)
            curves.append(sw.assign(dataset=name, method=method))
            for tgt in targets:
                row = threshold_for_episode_rate(sw, tgt)
                tf = threshold_for_episode_rate(dsw, tgt)
                m = episode_metrics(tk, z, tf.thr, dur_k, gap_s, tol_s)
                per = []
                for rec in tk.record.unique():
                    sub = tk[tk.record == rec]
                    per.append(episode_metrics(sub, z[sub.index.to_numpy()], tf.thr, dur_k,
                                               gap_s, tol_s)["false_episodes_per_hour"])
                    if tgt == sorted(targets)[len(targets) // 2]:
                        records.append({"dataset": name, "method": method, "record": rec,
                                        "false_episodes_per_hour": per[-1]})
                summary.append({
                    "dataset": name, "method": method, "target_per_h": tgt,
                    "oracle_sens_episode": row.sens_episode,
                    "oracle_sens_episode_V": row.sens_episode_V,
                    "oracle_sens_episode_S": row.sens_episode_S,
                    "oracle_false_per_hour": row.false_episodes_per_hour,
                    "transfer_false_per_hour": m["false_episodes_per_hour"],
                    "transfer_ratio": m["false_episodes_per_hour"] / tgt,
                    "transfer_sens_episode": m["sens_episode"],
                    "transfer_sens_episode_V": m["sens_episode_V"],
                    "transfer_sens_episode_S": m["sens_episode_S"],
                    "records_over_3x": float(np.mean(np.array(per) > 3 * tgt)),
                    "record_p90_false_per_hour": float(np.percentile(per, 90)),
                    "patients": tk.record.nunique(), "episodes": m["episodes"]})
    return pd.DataFrame(summary), pd.concat(curves, ignore_index=True), pd.DataFrame(records)
