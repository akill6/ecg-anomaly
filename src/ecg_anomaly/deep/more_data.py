"""Does the autoencoder get better with more patients and with several random seeds?

The autoencoder needs no labels, so it can learn from ANY recordings. Here the training beats of
the cross-validation fold are optionally joined by unlabeled beats of another database (SVDB,
78 more patients, a limited number of beats per record); the labels of that database are never
used. Averaging the scores of several networks trained from different random seeds reduces the
effect of a single lucky or unlucky initialisation.

Compared inside every patient-wise fold of DS1 (test fold = unseen patients of DS1):

    hand                      Isolation Forest on the 29 hand features (reference)
    hand+extra                the same, trained on the fold + extra unlabeled data (control: more
                              data may also help the hand-feature model)
    ae[...]                   Isolation Forest on the autoencoder code alone
    hand+ae[...]              hand features + autoencoder code

    [...] = (data: ds1 | ds1+extra) x (seeds: 1 | K)  ->  ds1/s1, ds1/sK, extra/s1, extra/sK
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import fit_score, make_variants
from ..evaluation.selection import make_folds
from ..features import FEATURE_SETS
from ..models import BaselineScorer
from .calibrate import normalized_latent
from .data import build_inputs, split_records


def subsample_per_record(table: pd.DataFrame, per_record: int, seed: int = 0) -> np.ndarray:
    """Row positions: at most ``per_record`` randomly chosen beats of every record (sorted)."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in table.groupby("record", sort=False).indices.items():
        keep.append(idx if len(idx) <= per_record else rng.choice(idx, per_record, replace=False))
    return np.sort(np.concatenate(keep))


def prepare(table, beats, durations, extra_table, extra_beats, k=5, per_record=600, seed=0):
    """Everything that does not depend on the fold (inputs, normalised hand features, folds)."""
    table = table.reset_index(drop=True)
    pos = subsample_per_record(extra_table.reset_index(drop=True), per_record, seed)
    ex = extra_table.reset_index(drop=True).iloc[pos].reset_index(drop=True)
    ex_beats = np.asarray(extra_beats, dtype=np.float32)[pos]
    return {
        "table": table, "durations": durations, "k": k, "seed": seed,
        "fold_of": table["record"].map(make_folds(table, k)).to_numpy(),
        "hand": make_variants(table, ["patient-abs"])["patient-abs"],
        "x": build_inputs(table, np.asarray(beats, dtype=np.float32), "rhythm"),
        "ex": ex, "ex_hand": make_variants(ex, ["patient-abs"])["patient-abs"],
        "ex_x": build_inputs(ex, ex_beats, "rhythm"),
    }


def _forest(train_x, test_x, seed, n_estimators):
    return BaselineScorer("iforest", seed=seed, n_estimators=n_estimators).fit(
        np.asarray(train_x)).score(np.asarray(test_x))


def run_fold(ctx: dict, f: int, seeds: int = 3, latent: int = 8, base: int = 16, epochs: int = 25,
             batch_size: int = 512, device=None, fa_per_hour: float = 100.0,
             n_estimators: int = 100, log=print):
    """One fold. Returns ``(rows, score_rows)`` (lists of dicts / DataFrames)."""
    from .autoencoder import encode, fit_autoencoder        # needs PyTorch
    from .evaluate import _row

    t, hand, x = ctx["table"], ctx["hand"], ctx["x"]
    ex, ex_hand, ex_x, seed = ctx["ex"], ctx["ex_hand"], ctx["ex_x"], ctx["seed"]
    tr_m, te_m = ctx["fold_of"] != f, ctx["fold_of"] == f
    te = t[te_m].reset_index(drop=True)
    rec_tr, rec_te, rec_ex = t.record[tr_m].to_numpy(), te.record.to_numpy(), ex.record.to_numpy()
    hours = sum(ctx["durations"][r] for r in te.record.unique()) / 3600.0
    cols = FEATURE_SETS["all"]
    scores = {}

    _, (scores["hand"],) = fit_score("iforest", "all", hand[tr_m], [hand[te_m]], seed, n_estimators)
    _, (scores["hand+extra"],) = fit_score("iforest", "all", pd.concat([hand[tr_m], ex_hand]),
                                           [hand[te_m]], seed, n_estimators)
    fit_recs, val_recs = split_records(rec_tr, 0.15, seed + f)
    fit_m, val_m = np.isin(rec_tr, fit_recs), np.isin(rec_tr, val_recs)
    x_tr, x_te = x[tr_m], x[te_m]
    per_seed = {"ds1": {"ae": [], "hand+ae": []}, "extra": {"ae": [], "hand+ae": []}}
    for s in range(seeds):
        for data in ("ds1", "extra"):
            fit_x = x_tr[fit_m] if data == "ds1" else np.concatenate([x_tr[fit_m], ex_x])
            log(f"[fold {f + 1}/{ctx['k']}] seed {s + 1}/{seeds}, training data {data}: "
                f"{len(fit_x)} beats")
            model, hist = fit_autoencoder(fit_x, x_tr[val_m], latent, base, epochs, batch_size,
                                          seed=seed + 100 * s + f, device=device)
            z_tr = normalized_latent(encode(model, x_tr), rec_tr)
            z_te = normalized_latent(encode(model, x_te), rec_te)
            h_tr, h_te = hand.loc[tr_m, cols].to_numpy(), hand.loc[te_m, cols].to_numpy()
            tr_ae, tr_hand_ae = z_tr.to_numpy(), np.hstack([h_tr, z_tr.to_numpy()])
            if data == "extra":
                z_ex = normalized_latent(encode(model, ex_x), rec_ex).to_numpy()
                tr_ae = np.vstack([tr_ae, z_ex])
                tr_hand_ae = np.vstack([tr_hand_ae, np.hstack([ex_hand[cols].to_numpy(), z_ex])])
            fs = seed + 100 * s + f
            per_seed[data]["ae"].append(_forest(tr_ae, z_te, fs, n_estimators))
            per_seed[data]["hand+ae"].append(_forest(tr_hand_ae, np.hstack([h_te, z_te.to_numpy()]),
                                                     fs, n_estimators))
            log(f"    epochs {len(hist['val'])}, best val {min(hist['val']):.4f}")
    for data in ("ds1", "extra"):
        for kind in ("ae", "hand+ae"):
            lst = per_seed[data][kind]
            scores[f"{kind}[{data}/s1]"] = lst[0]
            if seeds > 1:
                scores[f"{kind}[{data}/s{seeds}]"] = np.mean(lst, axis=0)

    base_cols = {"record": rec_te, "cls": te.cls.to_numpy(), "fold": f}
    rows = [_row(n, f, te, s, hours, fa_per_hour) for n, s in scores.items()]
    score_rows = [pd.DataFrame({**base_cols, "model": n, "score": s}) for n, s in scores.items()]
    log("    " + "  ".join(f"{r['model']} {r['auprc']:.3f}" for r in rows))
    return rows, score_rows
