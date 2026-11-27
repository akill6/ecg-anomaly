"""Where do the false alarms come from? Per-record breakdown of alarmed beats labelled N / X.

Only an analysis tool (labels are used to sort the alarms, never to raise them). For every record:

* ``false_per_hour``: alarmed beats labelled N (normal) or X (no annotation, i.e. a detection that
  is not a real beat or a missed annotation) per hour;
* ``share_X``: part of them with no annotation nearby (suspect: R-peak detector errors);
* ``share_isolated``: part with no other alarmed beat within ``gap_s`` (single odd beats) against
  runs of alarmed beats (a longer stretch of unusual beats);
* ``share_near_anomaly``: part within ``near`` beats of a true S / V / F beat (post-ectopic beats);
* ``top_features``: features whose normalised value is most unusual in the false beats of the
  record compared with all of its beats (needs ``z``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANOM = ("S", "V", "F")


def diagnose_record(rec: pd.DataFrame, thr: float, hours: float, gap_s: float = 3.0, near: int = 5,
                    z: pd.DataFrame | None = None, top: int = 3) -> dict:
    """``rec``: one record sorted by time with ``time_s``, ``cls``, ``score``; ``z`` optional
    normalised feature values aligned with ``rec``."""
    rec = rec.reset_index(drop=True)
    alarm = (rec["score"].to_numpy() > thr)
    cls = rec["cls"].to_numpy()
    fa = alarm & np.isin(cls, ["N", "X"])
    n = int(fa.sum())
    out = {"hours": hours, "beats": len(rec), "false_beats": n,
           "false_per_hour": n / hours if hours else np.nan, "top_features": ""}
    if n == 0:
        return {**out, "share_X": np.nan, "share_isolated": np.nan, "share_near_anomaly": np.nan}
    t = rec["time_s"].to_numpy()
    at = t[alarm]                                   # alarmed beats (all classes)
    isolated = np.array([((np.abs(at - ti) <= gap_s).sum() == 1) for ti in t[fa]])
    anom = np.isin(cls, ANOM)
    idx = np.flatnonzero(fa)
    near_anom = np.array([anom[max(0, i - near): i + near + 1].any() for i in idx])
    out.update(share_X=float((cls[fa] == "X").mean()), share_isolated=float(isolated.mean()),
               share_near_anomaly=float(near_anom.mean()))
    if z is not None and len(z):
        zz = z.reset_index(drop=True).abs()
        diff = zz[fa].median() - zz.median()
        out["top_features"] = ", ".join(f"{k} ({v:+.1f})" for k, v in
                                        diff.sort_values(ascending=False).head(top).items())
    return out


def diagnose(table: pd.DataFrame, thr: float, durations: dict, z: pd.DataFrame | None = None,
             **kw) -> pd.DataFrame:
    """One row per record. ``table``: ``record``, ``time_s``, ``cls``, ``score``."""
    table = table.reset_index(drop=True)
    rows = []
    for rec, idx in table.groupby("record", sort=False).indices.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(table["time_s"].to_numpy()[idx], kind="stable")]
        rows.append({"record": rec, **diagnose_record(
            table.iloc[idx], thr, durations[rec] / 3600.0,
            z=None if z is None else z.iloc[idx], **kw)})
    return pd.DataFrame(rows).sort_values("false_per_hour", ascending=False).reset_index(drop=True)


def noisy_report(table: pd.DataFrame, thr: float, durations: dict, gap_s: float = 3.0,
                 tol_s: float = 2.0) -> dict:
    """How many alarm episodes lie in noisy stretches, split into false and true episodes.

    ``table``: ``record``, ``time_s``, ``cls``, ``score``, ``noisy``. An episode is false when no
    S / V / F beat lies within ``tol_s`` of it, noisy when at least half of its alarmed beats are.
    Q beats are ignored. Reporting only: the alarms are not changed.
    """
    from .episodes import alarm_episodes
    table = table.reset_index(drop=True)
    rows = []
    for rec, idx in table.groupby("record", sort=False).indices.items():
        sub = table.iloc[np.asarray(idx)]
        sub = sub[sub["cls"] != "Q"].sort_values("time_s")
        t, cls = sub["time_s"].to_numpy(), sub["cls"].to_numpy()
        al, nz = (sub["score"].to_numpy() > thr), sub["noisy"].to_numpy().astype(bool)
        ep = alarm_episodes(sub["time_s"], pd.Series(al, index=sub.index), gap_s)
        at = t[np.isin(cls, ANOM)]
        for a, b in zip(ep["start"], ep["end"]):
            inside = al & (t >= a) & (t <= b)
            true = bool(((at >= a - tol_s) & (at <= b + tol_s)).any())
            rows.append((true, bool(nz[inside].mean() >= 0.5)))
    e = np.array(rows, dtype=bool).reshape(-1, 2)
    hours = sum(durations[r] for r in table["record"].unique()) / 3600.0
    false, true = e[~e[:, 0], 1], e[e[:, 0], 1]
    return {"false_episodes": len(false), "false_noisy": int(false.sum()),
            "true_episodes": len(true), "true_noisy": int(true.sum()),
            "false_per_hour": len(false) / hours,
            "false_per_hour_without_noisy": (len(false) - false.sum()) / hours}


def s_beat_report(x: pd.DataFrame, cls, record, unsup_score, sup_score, fpr: float = 0.01) -> dict:
    """What separates supraventricular (S) beats from normal ones? Analysis on development data.

    ``x``: normalised feature table (one column per feature); ``cls``: AAMI classes; ``unsup_score``
    / ``sup_score``: out-of-fold scores of the unsupervised / supervised model. Returns
    ``features`` (AUROC S vs N per feature, direction-free, and V vs N for comparison), ``models``
    (AUROC S vs N and share of S beats above the ``1 - fpr`` quantile of the N scores) and
    ``records`` (S beats and their detectability per record).
    """
    from sklearn.metrics import roc_auc_score
    cls, record = np.asarray(cls), np.asarray(record)
    n = cls == "N"

    def auc(score, pos):
        m = n | pos
        a = roc_auc_score(pos[m], np.asarray(score)[m])
        return max(a, 1 - a)

    s, v = cls == "S", cls == "V"
    feats = pd.DataFrame({"feature": list(x.columns),
                          "auroc_S": [auc(x[c].to_numpy(), s) for c in x.columns],
                          "auroc_V": [auc(x[c].to_numpy(), v) for c in x.columns]}
                         ).sort_values("auroc_S", ascending=False).reset_index(drop=True)
    models, found = [], {}
    for name, sc in (("unsupervised", unsup_score), ("supervised", sup_score)):
        sc = np.asarray(sc, dtype=float)
        thr = np.quantile(sc[n], 1 - fpr)
        found[name] = sc > thr
        models.append({"model": name, "auroc_S": auc(sc, s), "auroc_V": auc(sc, v),
                       "S_found_at_fpr": float((sc[s] > thr).mean()),
                       "V_found_at_fpr": float((sc[v] > thr).mean())})
    rec = pd.DataFrame({"record": record[s], "unsup": found["unsupervised"][s],
                        "sup": found["supervised"][s]}).groupby("record").agg(
        s_beats=("unsup", "size"), found_unsupervised=("unsup", "mean"),
        found_supervised=("sup", "mean")).sort_values("s_beats", ascending=False)
    return {"features": feats, "models": pd.DataFrame(models), "records": rec.reset_index()}
