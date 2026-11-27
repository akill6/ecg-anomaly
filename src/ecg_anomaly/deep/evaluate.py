"""Patient-wise cross-validation of the autoencoder against PCA and the hand-feature model.

Everything is fitted without labels on the training folds and scored on held-out patients
(development records only). Compared per fold:

    hand            IsolationForest on the 29 hand features (current best, patient-abs / all)
    pca-<ctx>       PCA reconstruction error (same inputs, same number of components)
    ae-<ctx>        convolutional autoencoder reconstruction error
    fusion          mean of hand and ae-rhythm scores, each scaled by train median / 90th pct

``<ctx>`` is ``shape`` (waveform only) or ``rhythm`` (waveform + two RR channels).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import fit_score, make_variants
from ..evaluation.metrics import auc_scores, sens_at_fp_rate
from ..evaluation.selection import make_folds
from .autoencoder import fit_autoencoder, reconstruct, score_autoencoder
from .data import beat_error, build_inputs, split_records
from .pca import PCAScorer


def scale_by_train(train_scores, scores) -> np.ndarray:
    """(s - median) / (q90 - median) of the TRAIN scores, so different scorers can be averaged."""
    med, q90 = np.median(train_scores), np.quantile(train_scores, 0.9)
    return (np.asarray(scores) - med) / max(q90 - med, 1e-12)


def _row(model: str, fold: int, te: pd.DataFrame, s, hours: float, fa: float) -> dict:
    a = auc_scores(te.cls, s)
    op = sens_at_fp_rate(te.cls, s, hours, fa)
    return {"model": model, "fold": fold, "auroc": a["auroc"], "auprc": a["auprc"],
            "auroc_V": auc_scores(te.cls, s, ("V",))["auroc"],
            "auroc_S": auc_scores(te.cls, s, ("S",))["auroc"],
            "auprc_S": auc_scores(te.cls, s, ("S",))["auprc"],
            f"sens@{fa:g}fa": op["sens_anomaly"], f"sens_S@{fa:g}fa": op["sens_S"]}


def cross_validate_deep(table: pd.DataFrame, beats, durations: dict, k: int = 5,
                        contexts=("shape", "rhythm"), latent: int = 16, base: int = 16,
                        epochs: int = 30, batch_size: int = 512, rr_weight: float = 1.0,
                        seed: int = 0, device=None, fa_per_hour: float = 100.0,
                        n_estimators: int = 100, log=print):
    """Returns ``(folds, scores, extras)``.

    ``folds``: one row per (model, fold) with AUROC / AUPRC / V / S metrics.
    ``scores``: per beat held-out scores of every model (for plots by class).
    ``extras``: dict with the learning curves and, for fold 0, the first model per context and
    its held-out inputs (for reconstruction figures).
    """
    table = table.reset_index(drop=True)
    beats = np.asarray(beats, dtype=np.float32)
    fold_of = table["record"].map(make_folds(table, k)).to_numpy()
    hand_tab = make_variants(table, ["patient-abs"])["patient-abs"]
    inputs = {c: build_inputs(table, beats, c) for c in contexts}
    rows, score_rows, extras = [], [], {"history": {}, "example": {}}
    for f in range(k):
        tr_m, te_m = fold_of != f, fold_of == f
        te = table[te_m].reset_index(drop=True)
        hours = sum(durations[r] for r in te.record.unique()) / 3600.0
        base_cols = {"record": te.record.to_numpy(), "cls": te.cls.to_numpy(), "fold": f}
        scores = {}

        h_tr, (h_te,) = fit_score("iforest", "all", hand_tab[tr_m], [hand_tab[te_m]], seed,
                                  n_estimators)
        scores["hand"] = h_te
        for ctx in contexts:
            x_tr, x_te = inputs[ctx][tr_m], inputs[ctx][te_m]
            rec_tr = table.record[tr_m].to_numpy()
            fit_recs, val_recs = split_records(rec_tr, 0.15, seed + f)
            fit_m, val_m = np.isin(rec_tr, fit_recs), np.isin(rec_tr, val_recs)
            log(f"[fold {f + 1}/{k}] {ctx}: training autoencoder on {fit_m.sum()} beats "
                f"({len(fit_recs)} patients), validating on {val_m.sum()} ({len(val_recs)})")
            model, hist = fit_autoencoder(x_tr[fit_m], x_tr[val_m], latent, base, epochs,
                                          batch_size, rr_weight=rr_weight, seed=seed + f,
                                          device=device)
            log(f"    stopped after {len(hist['val'])} epochs, best val "
                f"{min(hist['val']):.4f}")
            scores[f"ae-{ctx}"] = score_autoencoder(model, x_te, rr_weight)
            pca = PCAScorer(latent, rr_weight, seed).fit(x_tr)
            scores[f"pca-{ctx}"] = pca.score(x_te)
            if ctx == "rhythm":
                ae_tr = score_autoencoder(model, x_tr, rr_weight)
                scores["fusion"] = 0.5 * (scale_by_train(h_tr, h_te)
                                          + scale_by_train(ae_tr, scores["ae-rhythm"]))
            extras["history"][(f, ctx)] = hist
            if f == 0:
                extras["example"][ctx] = (model, x_te, te)
        for name, s in scores.items():
            rows.append(_row(name, f, te, s, hours, fa_per_hour))
            score_rows.append(pd.DataFrame({**base_cols, "model": name, "score": s}))
        done = pd.DataFrame([r for r in rows if r["fold"] == f])
        log("    " + "  ".join(f"{r.model} AUPRC {r.auprc:.3f}" for r in done.itertuples()))
    return pd.DataFrame(rows), pd.concat(score_rows, ignore_index=True), extras


def summarize_deep(folds: pd.DataFrame) -> pd.DataFrame:
    g = folds.groupby("model")
    metrics = [c for c in folds.columns if c not in ("model", "fold")]
    out = g[metrics].mean()
    for m in ("auprc", "auroc"):
        out[f"{m}_se"] = g[m].std() / np.sqrt(g[m].count())
    return out.sort_values("auprc", ascending=False).reset_index()
