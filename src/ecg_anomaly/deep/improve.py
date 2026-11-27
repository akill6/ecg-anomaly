"""Four ways to make the autoencoder more useful, compared by patient-wise CV (labels unused).

1. ``robust``   denoising training + trimming: after a first fit, the 10 % of beats of every
                training record with the largest error (likely anomalies the network has learned
                to copy) are dropped and the network is fine-tuned on the rest.
2. ``+cal``     the error of a beat divided by the median error of its own record (patient
                calibration; the error scale differs a lot between patients).
3. ``-latent``  an Isolation Forest on the 8-16 numbers of the encoder (latent code), normalised
                inside each record, instead of the raw reconstruction error.
4. ``hand+...`` the hand features and the latent code together in one Isolation Forest.

Models: hand, ae, ae+cal, ae-latent, hand+ae-latent, ae-robust, ae-robust+cal,
ae-robust-latent, hand+ae-robust-latent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import fit_score, make_variants
from ..evaluation.selection import make_folds
from ..features import FEATURE_SETS
from ..models import BaselineScorer
from .autoencoder import encode, fit_autoencoder, score_autoencoder
from .calibrate import calibrate_by_record_median, normalized_latent, trim_mask
from .data import build_inputs, split_records
from .evaluate import _row


def _iforest(train_x, test_x, seed, n_estimators):
    sc = BaselineScorer("iforest", seed=seed, n_estimators=n_estimators).fit(np.asarray(train_x))
    return sc.score(np.asarray(test_x))


def cross_validate_improved(table: pd.DataFrame, beats, durations: dict, k: int = 5,
                            latent: int = 8, base: int = 16, epochs: int = 30,
                            finetune_epochs: int = 15, batch_size: int = 512,
                            noise: float = 0.05, trim: float = 0.10, rr_weight: float = 1.0,
                            seed: int = 0, device=None, fa_per_hour: float = 100.0,
                            n_estimators: int = 100, log=print):
    """Returns ``(folds, scores)`` like ``evaluate.cross_validate_deep`` (rhythm input)."""
    table = table.reset_index(drop=True)
    beats = np.asarray(beats, dtype=np.float32)
    fold_of = table["record"].map(make_folds(table, k)).to_numpy()
    hand_tab = make_variants(table, ["patient-abs"])["patient-abs"]
    hand_cols = FEATURE_SETS["all"]
    x_all = build_inputs(table, beats, "rhythm")
    rows, score_rows = [], []
    for f in range(k):
        tr_m, te_m = fold_of != f, fold_of == f
        te = table[te_m].reset_index(drop=True)
        rec_tr, rec_te = table.record[tr_m].to_numpy(), te.record.to_numpy()
        hours = sum(durations[r] for r in te.record.unique()) / 3600.0
        x_tr, x_te = x_all[tr_m], x_all[te_m]
        scores = {}
        h_tr, (h_te,) = fit_score("iforest", "all", hand_tab[tr_m], [hand_tab[te_m]], seed,
                                  n_estimators)
        scores["hand"] = h_te
        fit_recs, val_recs = split_records(rec_tr, 0.15, seed + f)
        fit_m, val_m = np.isin(rec_tr, fit_recs), np.isin(rec_tr, val_recs)

        def variants(tag, model):
            err_te = score_autoencoder(model, x_te, rr_weight)
            scores[tag] = err_te
            scores[f"{tag}+cal"] = calibrate_by_record_median(err_te, rec_te)
            z_tr = normalized_latent(encode(model, x_tr), rec_tr)
            z_te = normalized_latent(encode(model, x_te), rec_te)
            scores[f"{tag}-latent"] = _iforest(z_tr, z_te, seed, n_estimators)
            h_z_tr = np.hstack([hand_tab.loc[tr_m, hand_cols].to_numpy(), z_tr.to_numpy()])
            h_z_te = np.hstack([hand_tab.loc[te_m, hand_cols].to_numpy(), z_te.to_numpy()])
            scores[f"hand+{tag}-latent"] = _iforest(h_z_tr, h_z_te, seed, n_estimators)

        log(f"[fold {f + 1}/{k}] plain autoencoder")
        m0, _ = fit_autoencoder(x_tr[fit_m], x_tr[val_m], latent, base, epochs, batch_size,
                                rr_weight=rr_weight, seed=seed + f, device=device)
        variants("ae", m0)
        log(f"[fold {f + 1}/{k}] robust autoencoder (noise {noise}, trim {trim:.0%})")
        m1, _ = fit_autoencoder(x_tr[fit_m], x_tr[val_m], latent, base, epochs, batch_size,
                                rr_weight=rr_weight, seed=seed + f, device=device, noise=noise)
        err_fit = score_autoencoder(m1, x_tr[fit_m], rr_weight)
        keep = trim_mask(err_fit, rec_tr[fit_m], trim)
        m1, _ = fit_autoencoder(x_tr[fit_m][keep], x_tr[val_m], latent, base, finetune_epochs,
                                batch_size, lr=3e-4, rr_weight=rr_weight, seed=seed + f,
                                device=device, noise=noise, init_model=m1)
        variants("ae-robust", m1)

        base_cols = {"record": rec_te, "cls": te.cls.to_numpy(), "fold": f}
        for name, s in scores.items():
            rows.append(_row(name, f, te, s, hours, fa_per_hour))
            score_rows.append(pd.DataFrame({**base_cols, "model": name, "score": s}))
        done = pd.DataFrame([r for r in rows if r["fold"] == f])
        log("    " + "  ".join(f"{r.model} {r.auprc:.3f}" for r in done.itertuples()))
    return pd.DataFrame(rows), pd.concat(score_rows, ignore_index=True)
