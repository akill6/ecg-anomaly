"""The assignment variant: 1D-CNN autoencoder trained on NORMAL beats only, reconstruction error as score.

    python scripts/research/phase24_ae_normal.py --features data/processed --ext data/processed_svdb
    python scripts/research/phase24_ae_normal.py --features data/processed --quick     # only checks that it runs

The database labels are used to PICK the normal training beats (MIT-BIH DS1). A patient's recording needs
no labels at all. For comparison the same network is also trained on all beats.

Fixed before the results:
  choice : the latent size (4, 8, 16) and the score (raw error, or error divided by the median error of
           the recording) with the highest mean AUPRC of the normal-only network in patient-wise
           cross-validation on DS1.
  test   : that one choice, trained on DS1, is scored on DS2 (and SVDB with --ext), next to the
           Isolation Forest of the app on the same beats. Nothing is changed afterwards.
Writes results/phase24/: cv.csv, test.csv, summary.txt, ae_normal.pt. The app is not changed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_anomaly.deep.autoencoder import fit_autoencoder, save_model, score_autoencoder
from ecg_anomaly.deep.calibrate import calibrate_by_record_median
from ecg_anomaly.deep.data import build_inputs, split_records
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features import FEATURE_SETS, load_dataset
from ecg_anomaly.models import BaselineScorer

NORM = "patient-abs-causal"
SCORES = ("raw", "per-record")


def metrics(cls, score) -> dict:
    a = auc_scores(cls, score)
    v = auc_scores(cls, score, positives=("V",))
    s = auc_scores(cls, score, positives=("S",))
    return dict(auroc=a["auroc"], auprc=a["auprc"], auroc_V=v["auroc"], auroc_S=s["auroc"])


def both_scores(model, x, records) -> dict:
    raw = score_autoencoder(model, x)
    return {"raw": raw, "per-record": calibrate_by_record_median(raw, records)}


def train(x, cls, rec, patients, latent: int, normal_only: bool, epochs: int, seed: int):
    """Fit on the beats of ``patients``; 20 % of them are held out for early stopping."""
    fit_p, val_p = split_records(patients, 0.2, seed=seed)
    ok = cls == "N" if normal_only else np.ones(len(cls), bool)
    model, hist = fit_autoencoder(x[np.isin(rec, fit_p) & ok], x[np.isin(rec, val_p) & ok],
                                  latent=latent, epochs=epochs, patience=8, seed=seed)
    return model, len(hist["val"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None, help="feature folder of an external database (SVDB)")
    ap.add_argument("--out", default="results/phase24")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    latents, folds, epochs = ((4,), 2, 2) if a.quick else ((4, 8, 16), a.folds, a.epochs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for folder in (a.features, a.ext):      # fail now, not after an hour of training
        if folder and not (Path(folder) / "features.csv.gz").exists():
            raise SystemExit(f"no features in {folder}: build them or drop the option")

    table, beats, _ = load_dataset(a.features)
    x = build_inputs(table, beats, "rhythm")
    cls, rec = table.cls.to_numpy(), table.record.to_numpy()
    dev = table.split.isin(["train", "val"]).to_numpy()
    records = np.random.default_rng(0).permutation(sorted(set(rec[dev])))

    rows = []
    for k, held in enumerate(np.array_split(records, folds)):
        rest = [r for r in records if r not in set(held)]
        te = dev & np.isin(rec, held)
        for latent in latents:
            for normal_only in (True, False):
                print(f"fold {k + 1}/{folds}, latent {latent}, {'normal' if normal_only else 'all'} beats")
                model, n_ep = train(x, cls, rec, rest, latent, normal_only, epochs, k)
                for name, s in both_scores(model, x[te], rec[te]).items():
                    rows.append(dict(fold=k, latent=latent, trained_on="normal" if normal_only else "all",
                                     score=name, epochs=n_ep, **metrics(cls[te], s)))
    cv = pd.DataFrame(rows)
    cv.to_csv(out / "cv.csv", index=False)
    mean = cv.groupby(["trained_on", "latent", "score"])[["auroc", "auprc", "auroc_V", "auroc_S"]].mean()
    latent, score = mean.loc["normal"].auprc.idxmax()
    latent = int(latent)

    sets = []
    test = table.split.eq("test").to_numpy()
    if test.any():
        sets.append(("MIT-BIH DS2", table[test], x[test]))
    if a.ext:
        e_table, e_beats, _ = load_dataset(a.ext)
        sets.append(("external", e_table, build_inputs(e_table, e_beats, "rhythm")))

    models = {n: train(x, cls, rec, list(records), latent, n == "normal", epochs, 0)[0]
              for n in ("normal", "all")}
    save_model(models["normal"], out / "ae_normal.pt")

    def feats(t):
        return make_variants(t, [NORM], 300)[NORM][FEATURE_SETS["all"]].to_numpy()

    dev_feats = feats(table[dev].reset_index(drop=True))
    forests = [BaselineScorer("iforest", seed=i, n_estimators=20 if a.quick else 200).fit(dev_feats)
               for i in range(5)]
    result = []
    for name, t, xs in sets:
        t = t.reset_index(drop=True)
        for n, model in models.items():
            s = both_scores(model, xs, t.record.to_numpy())[score]
            result.append(dict(data=name, model=f"autoencoder, trained on {n} beats",
                               **metrics(t.cls.to_numpy(), s)))
        f = feats(t)
        s = np.mean([m.score(f) for m in forests], axis=0)
        result.append(dict(data=name, model="Isolation Forest (app)", **metrics(t.cls.to_numpy(), s)))
    res = pd.DataFrame(result)
    res.to_csv(out / "test.csv", index=False)

    text = ("QUICK SMOKE RUN: these numbers mean nothing.\n" if a.quick else "")
    text += f"chosen on DS1: latent {latent}, score {score}\n\nDS1 cross-validation (mean of folds)\n"
    text += mean.round(3).to_string() + "\n\nTest\n" + (res.round(3).to_string(index=False) if len(res) else "no test data")
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text + f"\n\nsaved in {out}")


if __name__ == "__main__":
    main()
