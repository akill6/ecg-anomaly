"""Is the 1D-CNN autoencoder (and the app's Isolation Forest) over- or under-fitted?

    python scripts/check_fit.py --features data/processed            # CPU: well under an hour
    python scripts/check_fit.py --features data/processed --quick    # smoke run

Development patients only (MIT-BIH DS1); DS2 and the other databases are NOT touched, and the app
is not changed. Patients are split into folds; the held-out patients of a fold play no part in
training or early stopping. Labels are used only to measure, never to train.

  curves    : training and validation loss per epoch of the autoencoder.
  learning  : results on training and on held-out patients for a growing number of training patients.

Rules of thumb, fixed before the results (they are not proofs):
  overfitted  : reconstruction error on new patients > 1.5 x the error on training patients, or the
                validation loss ends > 1.1 x above its own minimum.
  underfitted : training used all allowed epochs and the validation loss still fell by more than 2 %
                over the last five, or the network does not reconstruct new patients better than PCA
                with the same number of numbers (16).
Writes results/check_fit/: curves.csv, learning.csv, check_fit.png, verdict.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ecg_anomaly.deep.autoencoder import fit_autoencoder, reconstruct
from ecg_anomaly.deep.data import beat_error, build_inputs, split_records
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features import FEATURE_SETS, load_dataset
from ecg_anomaly.models import BaselineScorer

LATENT = 16
NORM = "patient-abs-causal"          # the normalisation of the app


def auprc(cls, score) -> float:
    return float(auc_scores(np.asarray(cls), np.asarray(score))["auprc"])


def late_gain(val, last: int = 5) -> float:
    """Relative fall of the best validation loss during the last ``last`` epochs."""
    if len(val) <= last:
        return 1.0
    return float(1.0 - min(val) / min(val[:-last]))


def run(table, beats, sizes, folds: int, epochs: int, n_estimators: int, log=print):
    records = sorted(table.record.unique())
    order = np.random.default_rng(0).permutation(records)
    x = build_inputs(table, beats, "rhythm")
    feats = make_variants(table, [NORM], 300)[NORM][FEATURE_SETS["all"]].to_numpy()
    cls, rec = table.cls.to_numpy(), table.record.to_numpy()
    curves, learning = [], []
    for k, held in enumerate(np.array_split(order, folds)):
        rest = [r for r in order if r not in set(held)]
        train_all, val = split_records(rest, 0.2, seed=k)
        va, te = np.isin(rec, val), np.isin(rec, held)
        train_all = list(np.random.default_rng(k).permutation(train_all))
        steps = sorted({min(n, len(train_all)) for n in sizes} | {len(train_all)})
        for n in steps:
            tr = np.isin(rec, train_all[:n])
            log(f"fold {k + 1}/{folds}: {n} training patients, {tr.sum()} beats")
            model, hist = fit_autoencoder(x[tr], x[va], latent=LATENT, epochs=epochs, seed=k)
            err_tr = beat_error(x[tr], reconstruct(model, x[tr]))
            err_te = beat_error(x[te], reconstruct(model, x[te]))
            pca = PCA(min(LATENT, int(tr.sum()) - 1), random_state=0).fit(x[tr].reshape(tr.sum(), -1))
            flat = x[te].reshape(te.sum(), -1)
            err_pca = beat_error(x[te], pca.inverse_transform(pca.transform(flat)).reshape(x[te].shape))
            forest = BaselineScorer("iforest", seed=k, n_estimators=n_estimators).fit(feats[tr])
            learning.append(dict(
                fold=k, patients=n, full=n == len(train_all),
                ae_error_train=float(err_tr.mean()), ae_error_new=float(err_te.mean()),
                pca_error_new=float(err_pca.mean()),
                ae_auprc_train=auprc(cls[tr], err_tr), ae_auprc_new=auprc(cls[te], err_te),
                forest_auprc_train=auprc(cls[tr], forest.score(feats[tr])),
                forest_auprc_new=auprc(cls[te], forest.score(feats[te])),
                best_epoch=int(np.argmin(hist["val"])) + 1, epochs_run=len(hist["val"]),
                late_gain=late_gain(hist["val"]),
                val_end_over_min=float(hist["val"][-1] / min(hist["val"]))))
            if n == len(train_all):
                curves += [dict(fold=k, epoch=i + 1, train=a, val=b)
                           for i, (a, b) in enumerate(zip(hist["train"], hist["val"]))]
    return pd.DataFrame(curves), pd.DataFrame(learning)


def verdict(learning: pd.DataFrame, epochs: int) -> str:
    full = learning[learning.full]
    gap = full.ae_error_new.mean() / full.ae_error_train.mean()
    rise = full.val_end_over_min.mean()
    still = int(((full.epochs_run == epochs) & (full.late_gain > 0.02)).sum())
    beats_pca = full.ae_error_new.mean() < full.pca_error_new.mean()
    over = gap > 1.5 or rise > 1.1
    under = still > len(full) / 2 or not beats_pca
    means = full[["ae_auprc_train", "ae_auprc_new", "forest_auprc_train", "forest_auprc_new"]].mean()
    return "\n".join([
        f"autoencoder: error new / training patients = {gap:.2f} (overfitted above 1.5)",
        f"autoencoder: validation loss at the end / minimum = {rise:.2f} (overfitted above 1.1)",
        f"autoencoder: still improving at the last allowed epoch in {still} of {len(full)} folds",
        f"autoencoder: error on new patients {full.ae_error_new.mean():.4f}, PCA {full.pca_error_new.mean():.4f}",
        f"AUPRC autoencoder: training {means.ae_auprc_train:.3f}, new patients {means.ae_auprc_new:.3f}",
        f"AUPRC Isolation Forest (the app): training {means.forest_auprc_train:.3f}, "
        f"new patients {means.forest_auprc_new:.3f}",
        f"=> autoencoder overfitted by these rules: {'YES' if over else 'no'}",
        f"=> autoencoder underfitted by these rules: {'YES' if under else 'no'}"]) + "\n"


def figure(curves, learning, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for name, col, lab in (("train", "#3b6fb6", "training patients"), ("val", "#e08a2c", "validation")):
        axes[0].plot(curves.groupby("epoch")[name].mean(), color=col, label=lab)
    axes[0].set(title="Autoencoder loss per epoch (mean of folds)", xlabel="epoch", ylabel="loss")
    # by step of the learning curve, not by patient count: "all" is 13 patients in some folds and 14 in others,
    # and grouping by the count would put different folds into neighbouring points
    g = learning.assign(step=learning.groupby("fold").cumcount()).groupby("step").mean(numeric_only=True)
    full = learning[learning.full].patients
    ticks = [f"{n:.0f}" for n in g.patients.iloc[:-1]] + [f"all ({full.min()}-{full.max()})"]
    for ax, pre, title in ((axes[1], "ae", "Autoencoder"), (axes[2], "forest", "Isolation Forest (app)")):
        ax.plot(g.index, g[f"{pre}_auprc_train"], "o-", color="#3b6fb6", label="training patients")
        ax.plot(g.index, g[f"{pre}_auprc_new"], "o-", color="#e08a2c", label="new patients")
        ax.set(title=f"{title}: AUPRC", xlabel="number of training patients", ylim=(0, 1))
        ax.set_xticks(g.index, ticks)
    for ax in axes:
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--out", default="results/check_fit")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--quick", action="store_true", help="2 folds, 2 epochs: only checks that it runs")
    a = ap.parse_args()
    table, beats, _ = load_dataset(a.features)
    keep = table.split.isin(["train", "val"]).to_numpy()
    table, beats = table[keep].reset_index(drop=True), beats[keep]
    folds, epochs, sizes, trees = (2, 2, [3], 20) if a.quick else (a.folds, a.epochs, [3, 6, 9], 200)
    curves, learning = run(table, beats, sizes, folds, epochs, trees)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out / "curves.csv", index=False)
    learning.to_csv(out / "learning.csv", index=False)
    figure(curves, learning, out / "check_fit.png")
    text = verdict(learning, epochs)
    if a.quick:
        text = "QUICK SMOKE RUN: these numbers mean nothing.\n" + text
    (out / "verdict.txt").write_text(text)
    print("\n" + text + f"saved in {out}")


if __name__ == "__main__":
    main()
