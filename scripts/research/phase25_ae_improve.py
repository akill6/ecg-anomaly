"""Can the autoencoder trained on healthy people be made better? Nothing in the app changes.

    python scripts/research/phase25_ae_improve.py        # needs data/processed, data/processed_nsrdb, torch

Networks: each input (signal, DFT, DWT Haar, db2) with latent size 2 and 4, trained on healthy
people only. For each network several ways to turn the reconstruction error into a score:
whole beat or its 10 % worst points, weight of the rhythm channels, raw or relative to the previous
beats. Everything is chosen on MIT-BIH DS1 (mean AUPRC over four patient groups); DS2 is printed
for the chosen ones only. For comparison: the Isolation Forest, and a hybrid (Isolation Forest
features plus the autoencoder error). Writes results/phase25.txt and results/phase25_cv.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_anomaly.deep.autoencoder import fit_autoencoder
from ecg_anomaly.deep.data import split_records
from ecg_anomaly.demo.ae import DOMAINS, ae_inputs, calibrate_causal, reconstruct
from ecg_anomaly.demo.core import NORM, WINDOW
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features import FEATURE_SETS, load_dataset
from ecg_anomaly.models import BaselineScorer
from ecg_anomaly.stream.calibration import oof_scores

PARTS = ("mean", "worst10")
WEIGHTS = (0.3, 1.0, 3.0, 10.0)
SEEDS = tuple(range(5))


def errors(x, recon):
    """Per beat: (mean squared error, mean of the worst 10 %) of the beat, and the rhythm error."""
    d = (x.astype(float) - recon) ** 2
    wave = d[:, 0]
    k = max(wave.shape[1] // 10, 1)
    worst = np.partition(wave, -k, axis=1)[:, -k:]
    return {"mean": wave.mean(1), "worst10": worst.mean(1)}, d[:, 1:].mean((1, 2))


def quality(cls, rec, groups, score):
    m = [auc_scores(cls[np.isin(rec, g)], score[np.isin(rec, g)]) for g in groups]
    return {"auroc": np.mean([v["auroc"] for v in m]), "auprc": np.mean([v["auprc"] for v in m])}


def forest(X_dev, rec, X_test):
    oof = oof_scores(X_dev, rec, SEEDS)
    test = np.mean([BaselineScorer("iforest", seed=s, n_estimators=200).fit(X_dev).score(X_test)
                    for s in SEEDS], axis=0)
    return oof, test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--healthy", default="data/processed_nsrdb")
    ap.add_argument("--latent", type=int, nargs="*", default=[2, 4])
    ap.add_argument("--transform", nargs="*", default=list(DOMAINS), choices=DOMAINS)
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()

    table, beats, _ = load_dataset(a.features)
    healthy, h_beats, _ = load_dataset(a.healthy)
    dev = table.split.isin(["train", "val"]).to_numpy()
    test = table.split.eq("test").to_numpy()
    dt, tt = table[dev].reset_index(drop=True), table[test].reset_index(drop=True)
    cls, rec = dt.cls.to_numpy(), dt.record.to_numpy()
    groups = np.array_split(np.random.default_rng(0).permutation(sorted(set(rec))), 4)
    who, normal = healthy.record.to_numpy(), healthy.cls.to_numpy() == "N"
    fit_p, val_p = split_records(sorted(set(who)), 0.2, seed=0)

    Path("results").mkdir(exist_ok=True)
    rows, best = [], None
    for domain in a.transform:
        x = ae_inputs(healthy, h_beats, domain)
        x_dev, x_test = ae_inputs(dt, beats[dev], domain), ae_inputs(tt, beats[test], domain)
        for latent in a.latent:
            print(f"training on healthy people: {domain}, latent {latent}", flush=True)
            model, _ = fit_autoencoder(x[np.isin(who, fit_p) & normal], x[np.isin(who, val_p) & normal],
                                       latent=latent, epochs=a.epochs, patience=8, seed=0)
            weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            e_dev = errors(x_dev, reconstruct(weights, x_dev))
            e_test = errors(x_test, reconstruct(weights, x_test))
            for part in PARTS:
                for w in WEIGHTS:
                    raw = e_dev[0][part] + w * e_dev[1]
                    raw_test = e_test[0][part] + w * e_test[1]
                    for how in ("raw", "per-record"):
                        s = calibrate_causal(raw, rec) if how == "per-record" else raw
                        cfg = dict(input=domain, latent=latent, part=part, rhythm_weight=w, score=how)
                        rows.append({**cfg, **quality(cls, rec, groups, s)})
                        if best is None or rows[-1]["auprc"] > best[0]["auprc"]:
                            st = (calibrate_causal(raw_test, tt.record.to_numpy())
                                  if how == "per-record" else raw_test)
                            best = (rows[-1], s, st)
            pd.DataFrame(rows).to_csv("results/phase25_cv.csv", index=False)

    print("Isolation Forest and hybrid ...", flush=True)
    cols = FEATURE_SETS["all"]
    X_dev = make_variants(dt, [NORM], WINDOW)[NORM][cols].to_numpy()
    X_test = make_variants(tt, [NORM], WINDOW)[NORM][cols].to_numpy()
    cfg, ae_dev, ae_test = best
    plain = forest(X_dev, rec, X_test)
    hybrid = forest(np.column_stack([X_dev, np.log(ae_dev + 1e-9)]), rec,
                    np.column_stack([X_test, np.log(ae_test + 1e-9)]))

    cv = pd.DataFrame(rows).sort_values("auprc", ascending=False)
    lines = ["Chosen on DS1 only. Ten best autoencoder variants:",
             cv.head(10).round(3).to_string(index=False), ""]
    for name, s, st in (("autoencoder (best variant)", ae_dev, ae_test), ("Isolation Forest", *plain),
                        ("hybrid: forest + autoencoder error", *hybrid)):
        d, t = quality(cls, rec, groups, s), auc_scores(tt.cls.to_numpy(), st)
        lines.append(f"{name:36s} DS1 AUPRC {d['auprc']:.3f} AUROC {d['auroc']:.3f} | "
                     f"DS2 AUPRC {t['auprc']:.3f} AUROC {t['auroc']:.3f}")
    text = "\n".join(lines) + "\n"
    Path("results/phase25.txt").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
