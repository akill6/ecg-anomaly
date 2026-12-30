"""Train the 1D-CNN autoencoder on NORMAL beats and save it as the detector of the app.

    python scripts/build_ae_detector.py --healthy data/processed_nsrdb     # healthy people (the app)
    python scripts/build_ae_detector.py --out models/ds1_normal            # normal beats of patients

With --healthy (see scripts/research/prepare_healthy.py) the network learns only from people without
significant arrhythmias. It never sees a DS1 patient, so DS1 picks the latent size, the score and
the threshold directly; the report goes to results/ae_healthy.txt. Needs torch.

One autoencoder per input: the beat itself, its DFT, its DWT (Haar, db2). Writes
models/detector_ae.npz, detector_ae_dft.npz, detector_ae_haar.npz, detector_ae_db2.npz
(and results/ae_detector.txt).

The labels of MIT-BIH DS1 are used to pick the normal training beats; a patient's recording needs none.
The latent size (4, 8, 16) and the score (raw reconstruction error, or error relative to the previous
beats of the same recording) are chosen by patient-wise cross-validation on DS1. The same
out-of-fold scores give the false-alarm table for the threshold, so no patient is scored by a network
that saw him. DS2 is only reported, after everything is fixed.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "research"))  # research modules

import numpy as np
import pandas as pd

from ecg_anomaly.deep.autoencoder import fit_autoencoder, score_autoencoder
from ecg_anomaly.deep.data import beat_error, split_records
from ecg_anomaly.demo.ae import (DOMAINS, SCORES, AEDetector, ae_inputs, calibrate_causal,
                                 reconstruct, save_ae)
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.episodes import episode_sweep, threshold_grid


def train(x, cls, rec, patients, latent, epochs, seed):
    fit_p, val_p = split_records(patients, 0.2, seed=seed)
    normal = cls == "N"
    model, _ = fit_autoencoder(x[np.isin(rec, fit_p) & normal], x[np.isin(rec, val_p) & normal],
                               latent=latent, epochs=epochs, patience=8, seed=seed)
    return model, np.isin(rec, fit_p) & normal


def choose(cls, rec, records, scores, folds):
    """Mean AUROC / AUPRC over groups of DS1 patients for every (latent, score); the best AUPRC."""
    rows = []
    for (latent, name), s in scores.items():
        for held in np.array_split(records, folds):
            te = np.isin(rec, held)
            m = auc_scores(cls[te], s[te])
            rows.append(dict(latent=latent, score=name, auroc=m["auroc"], auprc=m["auprc"]))
    cv = pd.DataFrame(rows).groupby(["latent", "score"]).mean()
    latent, score = cv.auprc.idxmax()
    return cv, int(latent), score


def fit_healthy(domain, a, dt, dev, cls, rec, records):
    """Train on healthy people only; DS1 is used just to choose the settings."""
    table, beats, _ = load_dataset(a.healthy)
    x, normal = ae_inputs(table, beats, domain), table.cls.to_numpy() == "N"
    who = table.record.to_numpy()
    fit_p, val_p = split_records(sorted(set(who)), 0.2, seed=0)
    tr = np.isin(who, fit_p) & normal
    x_dev = ae_inputs(dt, dev, domain)
    models, scores, gaps = {}, {}, {}
    for latent in a.latent:
        print(f"{domain}: healthy people, latent {latent}", flush=True)
        model, _ = fit_autoencoder(x[tr], x[np.isin(who, val_p) & normal], latent=latent,
                                   epochs=a.epochs, patience=8, seed=0)
        err = score_autoencoder(model, x_dev)
        gaps[latent] = [(score_autoencoder(model, x[tr]).mean(), err[cls == "N"].mean())]
        models[latent] = model
        scores[(latent, "raw")], scores[(latent, "per-record")] = err, calibrate_causal(err, rec)
    cv, latent, score = choose(cls, rec, records, scores, a.folds)
    return models[latent], cv, latent, score, scores[(latent, score)], x_dev, int(tr.sum()), gaps


def fit_patients(domain, a, dt, dev, cls, rec, records):
    """Train on the normal beats of DS1 patients, patient-wise cross-validation."""
    x = ae_inputs(dt, dev, domain)
    scores, rows, gaps = {}, [], {}
    for latent in a.latent:
        oof = {name: np.zeros(len(dt)) for name in SCORES}
        for k, held in enumerate(np.array_split(records, a.folds)):
            print(f"{domain}: latent {latent}, fold {k + 1}/{a.folds}", flush=True)
            model, seen = train(x, cls, rec, [r for r in records if r not in set(held)], latent, a.epochs, k)
            te = np.isin(rec, held)
            err = score_autoencoder(model, x[te])
            gaps.setdefault(latent, []).append((score_autoencoder(model, x[seen]).mean(),
                                                err[cls[te] == "N"].mean()))
            oof["raw"][te] = err
            oof["per-record"][te] = calibrate_causal(err, rec[te])
            for name in SCORES:
                m = auc_scores(cls[te], oof[name][te])
                rows.append(dict(latent=latent, score=name, auroc=m["auroc"], auprc=m["auprc"]))
        scores.update({(latent, name): s for name, s in oof.items()})
    cv = pd.DataFrame(rows).groupby(["latent", "score"]).mean()
    latent, score = cv.auprc.idxmax()
    latent = int(latent)

    # final network: all DS1 patients, normal beats only
    fit_p, val_p = split_records(list(records), 0.15, seed=0)
    normal = cls == "N"
    model, _ = fit_autoencoder(x[np.isin(rec, fit_p) & normal], x[np.isin(rec, val_p) & normal],
                               latent=latent, epochs=a.epochs, patience=8, seed=0)
    n_train = int((np.isin(rec, fit_p) & normal).sum())
    return model, cv, latent, score, scores[(latent, score)], x, n_train, gaps


def build(domain, a, table, beats, durations, dt, dev, cls, rec, records) -> str:
    fit = fit_healthy if a.healthy else fit_patients
    model, cv, latent, score, s, x, n_train, gaps = fit(domain, a, dt, beats[dev], cls, rec, records)
    sweep = episode_sweep(dt, s, durations, threshold_grid(dt, s, 80), 3.0, 2.0)
    weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    det = AEDetector(weights, score, sweep, n_train, domain)

    # the app runs without PyTorch: the NumPy copy must give the same numbers
    sample = x[:: max(len(x) // 500, 1)]
    torch_err = score_autoencoder(model, sample)
    numpy_err = beat_error(sample, reconstruct(weights, sample))
    if not np.allclose(torch_err, numpy_err, rtol=1e-3, atol=1e-5):
        raise SystemExit("NumPy and PyTorch give different errors: not saved")
    name = "detector_ae.npz" if domain == "signal" else f"detector_ae_{domain}.npz"
    path = save_ae(det, Path(a.out) / name)

    how = ("trained on people without arrhythmias (nsrdb); DS1 used to choose the settings"
           if a.healthy else "DS1 cross-validation, trained on normal beats")
    text = f"===== input: {domain} =====\n{how} (mean of patient groups)\n{cv.round(3)}\n\n"
    text += f"chosen: latent {latent}, score {score}; {det.n_beats} normal training beats\n"
    seen, new = np.mean(gaps[latent], axis=0)
    text += (f"generalisation, error on normal beats: training patients {seen:.4f}, "
             f"new patients {new:.4f}, ratio {new / seen:.2f} (close to 1.00 = generalises)\n")
    test = table.split.eq("test").to_numpy()
    if test.any():
        t = table[test].reset_index(drop=True)
        m = auc_scores(t.cls.to_numpy(), det.score_beats(t, beats[test]))
        text += f"MIT-BIH DS2 (new patients): AUROC {m['auroc']:.3f}, AUPRC {m['auprc']:.3f}\n"
    return text + f"saved {path}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--out", default="models")
    ap.add_argument("--healthy", help="folder made by scripts/research/prepare_healthy.py: train on it only")
    ap.add_argument("--latent", type=int, nargs="*", default=[4, 8, 16])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--transform", nargs="*", default=list(DOMAINS), choices=DOMAINS)
    a = ap.parse_args()

    table, beats, durations = load_dataset(a.features)
    dev = table.split.isin(["train", "val"]).to_numpy()
    dt = table[dev].reset_index(drop=True)
    cls, rec = dt.cls.to_numpy(), dt.record.to_numpy()
    records = np.random.default_rng(0).permutation(sorted(set(rec)))

    report = ""
    Path("results").mkdir(exist_ok=True)
    target = Path("results") / ("ae_healthy.txt" if a.healthy else "ae_detector.txt")
    for domain in a.transform:
        text = build(domain, a, table, beats, durations, dt, dev, cls, rec, records)
        print("\n" + text, flush=True)
        report += text + "\n"
        target.write_text(report)     # kept even if a later one is stopped


if __name__ == "__main__":
    main()
