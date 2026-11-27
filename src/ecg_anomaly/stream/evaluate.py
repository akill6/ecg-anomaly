"""Alarm-level evaluation of the final model: offline vs causal normalisation, beats vs episodes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import fit_score, make_variants
from ..evaluation.metrics import sens_at_threshold
from .episodes import episode_metrics, episode_sweep, threshold_for_episode_rate, threshold_grid

NORM_LABEL = {"patient-abs": "offline", "patient-abs-causal": "causal"}


def evaluate_stream(dev: pd.DataFrame, dev_durations: dict, eval_sets: dict,
                    norms=("patient-abs", "patient-abs-causal"), targets=(2, 10, 30),
                    features: str = "all", gap_s: float = 3.0, tol_s: float = 2.0,
                    n_estimators: int = 200, seed: int = 0, n_grid: int = 120, log=print):
    """Fit Isolation Forest on the development beats (no labels) and score alarms on each set.

    ``eval_sets``: ``name -> (table, durations)``. For every normalisation (``offline``: median /
    IQR of the whole record, ``causal``: only the previous 300 beats, usable on a live stream) the
    function returns

    * ``summary``: per dataset / normalisation / target of false episodes per hour, the operating
      point with the lowest threshold that meets the target ON THAT DATASET (``target_met`` is False
      when even the strictest threshold of the grid raises more false alarms) (comparable across
      models, not deployable), and the "transfer" point whose threshold was fixed on the
      development beats (in-sample) and then applied unchanged;
    * ``curves``: the whole sweep;  ``records``: per-record numbers at the middle target.
    """
    summary, curves, records = [], [], []
    for norm in norms:
        label = NORM_LABEL.get(norm, norm)
        tr = make_variants(dev, [norm])[norm]
        evs = {n: make_variants(t, [norm])[norm] for n, (t, _) in eval_sets.items()}
        s_dev, outs = fit_score("iforest", features, tr, list(evs.values()), seed, n_estimators)
        dev_sweep = episode_sweep(dev, s_dev, dev_durations, threshold_grid(dev, s_dev, n_grid),
                                  gap_s, tol_s)
        log(f"[{label}] model fitted on {len(dev)} development beats")
        for (name, (table, dur)), s in zip(eval_sets.items(), outs):
            table = table.reset_index(drop=True)
            hours = sum(dur[r] for r in table.record.unique()) / 3600.0
            sw = episode_sweep(table, s, dur, threshold_grid(table, s, n_grid), gap_s, tol_s)
            beat = [sens_at_threshold(table.cls, s, t, hours, fp_classes=("N", "X"))
                    for t in sw.thr]
            sw["sens_beat"] = [b["sens_anomaly"] for b in beat]
            sw["sens_beat_V"] = [b["sens_V"] for b in beat]
            sw["sens_beat_S"] = [b["sens_S"] for b in beat]
            curves.append(sw.assign(dataset=name, norm=label))
            for tgt in targets:
                row = threshold_for_episode_rate(sw, tgt)
                tf = threshold_for_episode_rate(dev_sweep, tgt)
                tr_m = episode_metrics(table, s, tf.thr, dur, gap_s, tol_s)
                summary.append({"dataset": name, "norm": label, "target_per_h": tgt,
                                "target_met": bool(row.false_episodes_per_hour <= tgt),
                                **row.to_dict(),
                                **{f"transfer_{k}": tr_m[k] for k in (
                                    "false_episodes_per_hour", "sens_episode", "sens_episode_V",
                                    "sens_episode_S", "alarm_beats_per_hour")}})
            mid = threshold_for_episode_rate(sw, sorted(targets)[len(targets) // 2]).thr
            for rec in table.record.unique():
                sub = table[table.record == rec]
                m = episode_metrics(sub, s[sub.index.to_numpy()], mid, dur, gap_s, tol_s)
                records.append({"dataset": name, "norm": label, "record": rec,
                                "hours": dur[rec] / 3600.0, **m})
    return (pd.DataFrame(summary), pd.concat(curves, ignore_index=True), pd.DataFrame(records))
