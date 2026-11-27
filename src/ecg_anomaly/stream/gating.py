"""Noise gating: do not raise alarms on noisy or unusable stretches of the recording.

A gate is a rule on the per-beat signal quality (``stream.quality``). A gated beat gets the lowest
score, so it can never be alarmed; its true label (if it was a real anomaly) still counts, so the
cost of gating shows up honestly as lost sensitivity. The rule is chosen on the DEVELOPMENT
records only (out-of-fold scores); DS2 / SVDB just report what that choice does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import make_variants
from ..features import FEATURE_SETS
from .calibration import forest_scores, oof_scores
from .episodes import (
    ANOMALY,
    episode_metrics,
    episode_sweep,
    threshold_for_episode_rate,
    threshold_grid,
)

GATES = {
    "none": None,
    "bad segment": ("bad", None),
    "noise > 2": ("noise_ratio", 2.0),
    "noise > 3": ("noise_ratio", 3.0),
    "noise > 5": ("noise_ratio", 5.0),
    "range > 3": ("p2p_ratio", 3.0),
}


def attach_quality(table: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    """Add the quality columns to the beat table (beats missing in ``quality`` count as clean)."""
    q = quality.drop_duplicates(["record", "sample"])
    out = table.reset_index(drop=True).merge(q, on=["record", "sample"], how="left")
    out["noise_ratio"] = out["noise_ratio"].fillna(1.0)
    out["p2p_ratio"] = out["p2p_ratio"].fillna(1.0)
    out["bad"] = out["bad"].fillna(False).astype(bool)
    if len(out) != len(table):
        raise ValueError("quality table has duplicate beats")
    return out


def gate_mask(table: pd.DataFrame, rule) -> np.ndarray:
    """True where alarms are suppressed."""
    if rule is None:
        return np.zeros(len(table), dtype=bool)
    col, thr = rule
    return table[col].to_numpy().astype(bool) if thr is None else table[col].to_numpy() > thr


def _gated(score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, score.min() - 1.0, score)


def _per_record_false(table, score, thr, dur, gap_s, tol_s):
    return [episode_metrics(sub, score[sub.index.to_numpy()], thr, dur, gap_s, tol_s)
            ["false_episodes_per_hour"] for _, sub in table.groupby("record", sort=False)]


def evaluate_gates(dev: pd.DataFrame, dev_durations: dict, eval_sets: dict, quality: dict,
                   norm: str = "patient-abs-causal", features: str = "all", n_seeds: int = 3,
                   k: int = 5, targets=(2, 10, 30), select_target: float = 10.0,
                   min_gain: float = 0.02, gap_s: float = 3.0, tol_s: float = 2.0,
                   n_estimators: int = 200, n_grid: int = 100, log=print) -> pd.DataFrame:
    """Effect of every gate. ``quality``: name -> quality table, with the key ``"dev"`` for ``dev``
    and one entry per evaluation set. The gate is chosen on development data: the one with the
    best episode sensitivity at ``select_target`` false episodes per hour (out-of-fold scores), but
    only if it beats ``none`` by at least ``min_gain``.
    """
    cols = FEATURE_SETS[features]
    dev = attach_quality(dev, quality["dev"])
    seeds = tuple(range(n_seeds))
    Xd = make_variants(dev, [norm])[norm][cols].to_numpy()
    sets = {n: attach_quality(t, quality[n]) for n, (t, _) in eval_sets.items()}
    Xs = [make_variants(t, [norm])[norm][cols].to_numpy() for t in sets.values()]
    _, tests = forest_scores(Xd, Xs, seeds, n_estimators)
    log("final ensemble fitted; computing out-of-fold development scores ...")
    s_dev = oof_scores(Xd, dev["record"].to_numpy(), seeds, k, n_estimators)

    rows, dev_gain = [], {}
    for g, rule in GATES.items():
        md = gate_mask(dev, rule)
        sd = _gated(s_dev, md)
        dsw = episode_sweep(dev, sd, dev_durations, threshold_grid(dev, sd, n_grid), gap_s, tol_s)
        dev_gain[g] = float(threshold_for_episode_rate(dsw, select_target).sens_episode)
        for (name, (_, dur)), s in zip(eval_sets.items(), tests):
            t = sets[name]
            m = gate_mask(t, rule)
            sg = _gated(s, m)
            sw = episode_sweep(t, sg, dur, threshold_grid(t, sg, n_grid), gap_s, tol_s)
            anom = t["cls"].isin(ANOMALY).to_numpy()
            for tgt in targets:
                o = threshold_for_episode_rate(sw, tgt)
                thr = threshold_for_episode_rate(dsw, tgt).thr
                r = episode_metrics(t, sg, thr, dur, gap_s, tol_s)
                per = np.array(_per_record_false(t, sg, thr, dur, gap_s, tol_s))
                rows.append({"dataset": name, "gate": g, "target_per_h": tgt,
                             "beats_gated": float(m.mean()),
                             "anomalous_beats_gated": float(m[anom].mean()) if anom.any() else np.nan,
                             "oracle_sens_episode": o.sens_episode,
                             "oracle_sens_episode_S": o.sens_episode_S,
                             "oracle_sens_episode_V": o.sens_episode_V,
                             "transfer_false_per_hour": r["false_episodes_per_hour"],
                             "transfer_ratio": r["false_episodes_per_hour"] / tgt,
                             "transfer_sens_episode": r["sens_episode"],
                             "record_p90_false_per_hour": float(np.percentile(per, 90)),
                             "records_over_3x": float(np.mean(per > 3 * tgt))})
    out = pd.DataFrame(rows)
    best = max(dev_gain, key=dev_gain.get)
    chosen = best if dev_gain[best] - dev_gain["none"] >= min_gain else "none"
    out["dev_sens_episode"] = out["gate"].map(dev_gain)
    out["selected_on_dev"] = out["gate"] == chosen
    log(f"development sensitivity at {select_target:g} false episodes/h: "
        + ", ".join(f"{g} {v:.3f}" for g, v in dev_gain.items()) + f" -> chosen: {chosen}")
    return out
