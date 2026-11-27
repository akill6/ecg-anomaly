"""Supervised reference: the cost of having no labels.

Same features, same normalisation (previous 300 beats), same development / evaluation records, same
episode metrics and the same rule for the alarm threshold (patient-wise out-of-fold development
scores, wanted false episodes per hour) as the unsupervised detector. The only difference: a
classifier is trained WITH the labels of the development records (S, V, F against N and X; Q beats
are left out of training). Evaluation labels are used only for the metrics, as before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from .episodes import (
    ANOMALY,
    episode_metrics,
    episode_sweep,
    threshold_for_episode_rate,
    threshold_grid,
)


def _fit(X, y, seed=0):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed).fit(X, y)


def supervised_oof(X, y, groups, k: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold anomaly probability of every development beat (records never split).

    ``y``: 1 anomaly, 0 normal, -1 unlabelled / ignored (not used for training)."""
    out = np.zeros(len(X))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        tr = tr[y[tr] >= 0]
        out[te] = _fit(X[tr], y[tr], seed).predict_proba(X[te])[:, 1]
    return out


def _target(cls) -> np.ndarray:
    cls = np.asarray(cls)
    return np.where(cls == "Q", -1, np.isin(cls, ANOMALY).astype(int))


def evaluate_supervised(dev_x, dev_table: pd.DataFrame, dev_durations: dict, sets: dict,
                        unsup_dev, unsup_sets: dict, targets=(2, 10, 30), k: int = 5,
                        gap_s: float = 3.0, tol_s: float = 2.0, n_grid: int = 100) -> pd.DataFrame:
    """Supervised vs unsupervised side by side.

    ``dev_x``: feature matrix of the development beats; ``dev_table``: its rows (``record``,
    ``cls``, ``time_s``). ``sets``: name -> (table, matrix, durations). ``unsup_dev`` /
    ``unsup_sets``: scores of the unsupervised detector for the development beats (out-of-fold) and
    for every set. Returns one row per method, set and wanted false-episode rate.
    """
    dev_table = dev_table.reset_index(drop=True)
    y = _target(dev_table["cls"])
    sup_oof = supervised_oof(dev_x, y, dev_table["record"].to_numpy(), k)
    model = _fit(dev_x[y >= 0], y[y >= 0])
    methods = {"unsupervised (Isolation Forest)": (np.asarray(unsup_dev), unsup_sets),
               "supervised (gradient boosting)": (sup_oof,
                                                  {n: model.predict_proba(x)[:, 1]
                                                   for n, (_, x, _) in sets.items()})}
    rows = []
    for name, (dev_s, scores) in methods.items():
        sw = episode_sweep(dev_table, dev_s, dev_durations, threshold_grid(dev_table, dev_s, n_grid),
                           gap_s, tol_s)
        for ds, (tab, _, dur) in sets.items():
            tab = tab.reset_index(drop=True)
            s = np.asarray(scores[ds])
            yt = _target(tab["cls"])
            ok = yt >= 0
            auroc = roc_auc_score(yt[ok], s[ok]) if len(set(yt[ok])) == 2 else np.nan
            auprc = average_precision_score(yt[ok], s[ok]) if len(set(yt[ok])) == 2 else np.nan
            sw_eval = episode_sweep(tab, s, dur, threshold_grid(tab, s, n_grid), gap_s, tol_s)
            for tgt in targets:
                # "development": threshold fixed on the development records (deployable);
                # "matched": threshold that gives the wanted rate on THIS set (comparable across
                # models at the same false alarm rate, not deployable)
                for how, thr in (("development", float(threshold_for_episode_rate(sw, tgt).thr)),
                                 ("matched", float(threshold_for_episode_rate(sw_eval, tgt).thr))):
                    m = episode_metrics(tab, s, thr, dur, gap_s, tol_s)
                    rows.append({"method": name, "dataset": ds, "threshold": how,
                                 "target_per_h": tgt, "auroc_beat": auroc, "auprc_beat": auprc,
                                 "sens_episode": m["sens_episode"],
                                 "sens_episode_V": m.get("sens_episode_V", np.nan),
                                 "sens_episode_S": m.get("sens_episode_S", np.nan),
                                 "false_episodes_per_hour": m["false_episodes_per_hour"],
                                 "obtained_over_wanted": m["false_episodes_per_hour"] / tgt})
    return pd.DataFrame(rows)
