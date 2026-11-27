"""More honest and more stable thresholds.

Two weaknesses of the first version:

* The threshold was read from the development beats' OWN scores, i.e. from beats the Isolation
  Forest had been trained on. Those look more normal than a new patient's beats, so the same
  threshold raised about twice the wanted false alarms on new patients. ``oof_scores`` scores
  every development patient with a model that never saw that patient (patient-wise
  out-of-fold), which is what a new patient looks like to the final model.
* One Isolation Forest depends on its random seed. Averaging several forests
  (``seeds``) gives a more stable score.

No labels are used (the folds are made from record names only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import make_variants
from ..features import FEATURE_SETS
from ..models import BaselineScorer
from .episodes import (
    episode_metrics,
    episode_sweep,
    threshold_for_episode_rate,
    threshold_grid,
)


def label_free_folds(records, k: int = 5) -> dict:
    """Round-robin assignment of whole records to ``k`` folds (no labels)."""
    return {r: i % k for i, r in enumerate(sorted(set(records)))}


def forest_scores(X_train, X_tests, seeds=(0,), n_estimators: int = 200):
    """Mean score of one Isolation Forest per seed. Returns ``(train_scores, [test_scores])``."""
    tr, tests = [], [[] for _ in X_tests]
    for sd in seeds:
        m = BaselineScorer("iforest", seed=sd, n_estimators=n_estimators).fit(X_train)
        tr.append(m.score(X_train))
        for i, X in enumerate(X_tests):
            tests[i].append(m.score(X))
    return np.mean(tr, axis=0), [np.mean(t, axis=0) for t in tests]


def oof_scores(X, records, seeds=(0,), k: int = 5, n_estimators: int = 200) -> np.ndarray:
    """Patient-wise out-of-fold scores of the development beats."""
    X, rec = np.asarray(X, dtype=float), np.asarray(records)
    fold = np.array([label_free_folds(rec, k)[r] for r in rec])
    out = np.empty(len(X))
    for f in range(k):
        m = fold == f
        if not m.any() or m.all():
            continue
        _, (s,) = forest_scores(X[~m], [X[m]], seeds, n_estimators)
        out[m] = s
    return out


def evaluate_calibration(dev: pd.DataFrame, dev_durations: dict, eval_sets: dict,
                         norm: str = "patient-abs-causal", features: str = "all",
                         n_seeds: int = 5, k: int = 5, targets=(2, 10, 30), gap_s: float = 3.0,
                         tol_s: float = 2.0, n_estimators: int = 200, n_grid: int = 120,
                         log=print):
    """Four variants: one forest or an ensemble, threshold from in-sample or out-of-fold scores.

    Returns a DataFrame: per dataset / variant / target the best sensitivity reachable on the
    evaluation set ("oracle") and the "transfer" result of the threshold fixed on development
    scores (false episodes per hour obtained, ratio to the wanted value, episode sensitivity).
    """
    cols = FEATURE_SETS[features]
    dev = dev.reset_index(drop=True)
    Xd = make_variants(dev, [norm])[norm][cols].to_numpy()
    Xs = [make_variants(t.reset_index(drop=True), [norm])[norm][cols].to_numpy()
          for t, _ in eval_sets.values()]
    rows = []
    for ens, seeds in (("single", (0,)), (f"ensemble{n_seeds}", tuple(range(n_seeds)))):
        s_in, tests = forest_scores(Xd, Xs, seeds, n_estimators)
        log(f"[{ens}] final model fitted; computing out-of-fold scores ...")
        s_oof = oof_scores(Xd, dev["record"].to_numpy(), seeds, k, n_estimators)
        for how, s_dev in (("in-sample", s_in), ("out-of-fold", s_oof)):
            dsw = episode_sweep(dev, s_dev, dev_durations, threshold_grid(dev, s_dev, n_grid),
                                gap_s, tol_s)
            for (name, (table, dur)), s in zip(eval_sets.items(), tests):
                table = table.reset_index(drop=True)
                sw = episode_sweep(table, s, dur, threshold_grid(table, s, n_grid), gap_s, tol_s)
                for tgt in targets:
                    o = threshold_for_episode_rate(sw, tgt)
                    thr = threshold_for_episode_rate(dsw, tgt).thr
                    m = episode_metrics(table, s, thr, dur, gap_s, tol_s)
                    rows.append({"dataset": name, "forest": ens, "threshold_from": how,
                                 "target_per_h": tgt,
                                 "oracle_sens_episode": o.sens_episode,
                                 "oracle_sens_episode_S": o.sens_episode_S,
                                 "transfer_false_per_hour": m["false_episodes_per_hour"],
                                 "transfer_ratio": m["false_episodes_per_hour"] / tgt,
                                 "transfer_sens_episode": m["sens_episode"],
                                 "transfer_sens_episode_V": m["sens_episode_V"],
                                 "transfer_sens_episode_S": m["sens_episode_S"]})
    return pd.DataFrame(rows)


def deployed_scores(dev: pd.DataFrame, dev_durations: dict, eval_sets: dict,
                    norm: str = "patient-abs-causal", features: str = "all", n_seeds: int = 5,
                    k: int = 5, target: float = 10.0, gap_s: float = 3.0, tol_s: float = 2.0,
                    n_estimators: int = 200, n_grid: int = 120):
    """The configuration the demo uses: ensemble of ``n_seeds`` forests and the out-of-fold
    threshold for ``target`` false episodes per hour. Returns ``(scores, thr)`` where ``scores``
    maps every evaluation set name to its score vector (row order of its table)."""
    cols = FEATURE_SETS[features]
    dev = dev.reset_index(drop=True)
    seeds = tuple(range(n_seeds))
    Xd = make_variants(dev, [norm])[norm][cols].to_numpy()
    Xs = [make_variants(t.reset_index(drop=True), [norm])[norm][cols].to_numpy()
          for t, _ in eval_sets.values()]
    _, tests = forest_scores(Xd, Xs, seeds, n_estimators)
    s_dev = oof_scores(Xd, dev["record"].to_numpy(), seeds, k, n_estimators)
    sw = episode_sweep(dev, s_dev, dev_durations, threshold_grid(dev, s_dev, n_grid), gap_s, tol_s)
    return dict(zip(eval_sets, tests)), float(threshold_for_episode_rate(sw, target).thr)
