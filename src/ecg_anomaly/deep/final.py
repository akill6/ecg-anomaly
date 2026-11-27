"""One-time comparison: hand features vs hand features + autoencoder latent code.

Both models are fitted without labels on the development records (DS1) and scored on data that
did not take part in model selection. The autoencoder uses the CHEAPEST variant that the
cross-validation supported (plain training, 8-number latent code, rhythm channels); its code is
normalised inside each record and appended to the 29 hand features of an Isolation Forest.
Reported with patient-bootstrap confidence intervals and PAIRED differences (same resampled
patients for both models). The main metric is sensitivity at a fixed number of false alarms per
hour, in which the cross-validation showed the most consistent change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.experiment import fit_score, make_variants, summarize_scores
from ..evaluation.metrics import dominated_by, paired_patient_bootstrap, paired_sens_bootstrap
from ..features import FEATURE_SETS
from ..models import BaselineScorer
from .autoencoder import encode, fit_autoencoder
from .calibrate import normalized_latent
from .data import build_inputs, split_records


def evaluate_final_ae(dev_table: pd.DataFrame, dev_beats, eval_sets: dict, latent: int = 8,
                      base: int = 16, epochs: int = 30, batch_size: int = 512, seed: int = 0,
                      device=None, fp_targets=(30, 100), n_boot: int = 500,
                      n_estimators: int = 100, log=print):
    """``eval_sets``: ``name -> (table, beats, durations)``.

    Returns ``(results, scores, history)``. ``results`` has one row per (dataset, model) with
    metrics and CIs and, for the combined model, paired differences against ``hand``.
    """
    dev_table = dev_table.reset_index(drop=True)
    hand_dev = make_variants(dev_table, ["patient-abs"])["patient-abs"]
    hand_eval = {n: make_variants(t.reset_index(drop=True), ["patient-abs"])["patient-abs"]
                 for n, (t, _, _) in eval_sets.items()}
    names = list(eval_sets)
    _, hand_scores = fit_score("iforest", "all", hand_dev, [hand_eval[n] for n in names], seed,
                               n_estimators)
    log("fitted hand: patient-abs / iforest / all")

    rec_dev = dev_table.record.to_numpy()
    x_dev = build_inputs(dev_table, dev_beats, "rhythm")
    fit_recs, val_recs = split_records(rec_dev, 0.15, seed)
    fit_m, val_m = np.isin(rec_dev, fit_recs), np.isin(rec_dev, val_recs)
    log(f"training autoencoder on {fit_m.sum()} beats ({len(fit_recs)} patients), validating on "
        f"{val_m.sum()} ({len(val_recs)})")
    model, hist = fit_autoencoder(x_dev[fit_m], x_dev[val_m], latent, base, epochs, batch_size,
                                  seed=seed, device=device)
    log(f"  stopped after {len(hist['val'])} epochs, best val {min(hist['val']):.4f}")
    cols = FEATURE_SETS["all"]
    z_dev = normalized_latent(encode(model, x_dev), rec_dev)
    sc = BaselineScorer("iforest", seed=seed, n_estimators=n_estimators).fit(
        np.hstack([hand_dev[cols].to_numpy(), z_dev.to_numpy()]))
    combo_scores = []
    for n in names:
        t, b, _ = eval_sets[n]
        t = t.reset_index(drop=True)
        z = normalized_latent(encode(model, build_inputs(t, b, "rhythm")), t.record.to_numpy())
        combo_scores.append(sc.score(np.hstack([hand_eval[n][cols].to_numpy(), z.to_numpy()])))
    log("fitted hand+autoencoder")

    scores = {(n, "hand"): s for n, s in zip(names, hand_scores)}
    scores.update({(n, "hand+ae"): s for n, s in zip(names, combo_scores)})
    rows = []
    for n in names:
        table, _, durations = eval_sets[n]
        table = table.reset_index(drop=True)
        hours = sum(durations[r] for r in table.record.unique()) / 3600
        df = table[["record", "cls"]].copy()
        df["hand"], df["hand+ae"] = scores[(n, "hand")], scores[(n, "hand+ae")]
        for label in ("hand", "hand+ae"):
            d = df.rename(columns={label: "score"})[["record", "cls", "score"]]
            row = {"dataset": n, "model": label, "patients": table.record.nunique(),
                   "hours": hours}
            row.update(summarize_scores(d, hours, fp_targets, n_boot, seed))
            if label != "hand":
                row.update(paired_patient_bootstrap(df, "hand", label, n_boot, seed))
                row.update(paired_sens_bootstrap(df, "hand", label, durations, fp_targets,
                                                 n_boot, seed))
            row["s_dominated"] = ",".join(dominated_by(table, "S"))
            rows.append(row)
    return pd.DataFrame(rows), scores, hist
