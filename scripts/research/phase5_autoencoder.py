"""Step 4: 1D-CNN autoencoder vs PCA vs hand-feature model (patient-wise CV on DS1).

    pip install torch            (CPU build is enough)
    python scripts/research/phase5_autoencoder.py --features data/processed

Development records only (train + val); the test split and external data are NOT touched.
Use --quick for a short smoke run (a few minutes). Writes to results/:
ae_folds.csv, ae_summary.csv, ae_scores.csv.gz, ae_comparison.png, ae_reconstructions.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_anomaly.deep.autoencoder import reconstruct, save_model
from ecg_anomaly.deep.evaluate import cross_validate_deep, summarize_deep
from ecg_anomaly.features import load_dataset

COL = {"hand": "#3b6fb6", "pca-shape": "#b9b9b9", "pca-rhythm": "#8c8c8c",
       "ae-shape": "#e08a2c", "ae-rhythm": "#3a9d78", "fusion": "#9a5fb4"}
NAMES = {"hand": "Hand features\n(iforest, all)", "pca-shape": "PCA\nshape", "pca-rhythm": "PCA\n+rhythm",
         "ae-shape": "Autoencoder\nshape", "ae-rhythm": "Autoencoder\n+rhythm",
         "fusion": "Hand + AE\nfusion"}


def comparison_figure(folds, summ, scores, path):
    order = [m for m in NAMES if m in set(summ.model)]
    s = summ.set_index("model").loc[order]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for ax, (m, se, title) in zip(axes[:3], [("auprc", "auprc_se", "AUPRC (all anomalies)"),
                                             ("auprc_S", None, "AUPRC, S beats"),
                                             ("auroc", "auroc_se", "AUROC (all anomalies)")]):
        x = np.arange(len(order))
        err = s[se].to_numpy() if se else None
        ax.bar(x, s[m], 0.72, yerr=err, color=[COL[o] for o in order], capsize=3,
               error_kw={"lw": 1, "ecolor": "#444"})
        ax.set_xticks(x, [NAMES[o] for o in order], fontsize=7.5)
        ax.set_title(title, fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    ax = axes[3]
    sub = scores[scores.model == ("ae-rhythm" if "ae-rhythm" in order else order[0])]
    classes = [c for c in ("N", "S", "V", "F") if (sub.cls == c).any()]
    data = [np.log10(sub.score[sub.cls == c].to_numpy() + 1e-6) for c in classes]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
    ax.set_xticks(range(1, len(classes) + 1), classes)
    for patch, c in zip(bp["boxes"], classes):
        patch.set(facecolor="#9fd3bf" if c == "N" else "#f0b27a", edgecolor="#444")
    for med in bp["medians"]:
        med.set(color="#222")
    ax.set_title("Reconstruction error by class\n(autoencoder +rhythm, log10)", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    k = folds.fold.nunique()
    fig.suptitle(f"Autoencoder vs PCA vs hand features: patient-wise {k}-fold CV on DS1 "
                 "(error bars: standard error over folds)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)


def reconstruction_figure(extras, path, seed=0):
    ctx = "shape" if "shape" in extras["example"] else next(iter(extras["example"]))
    model, x_te, te = extras["example"][ctx]
    rng = np.random.default_rng(seed)
    classes = [c for c in ("N", "S", "V") if (te.cls == c).sum() >= 3]
    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(len(classes) + 1, 3, height_ratios=[1] * len(classes) + [1.05])
    for r, c in enumerate(classes):
        idx = rng.choice(np.flatnonzero((te.cls == c).to_numpy()), 3, replace=False)
        rec = reconstruct(model, x_te[idx])
        for j in range(3):
            ax = fig.add_subplot(gs[r, j])
            ax.plot(x_te[idx[j], 0], color="#444", lw=1.4, label="original")
            ax.plot(rec[j, 0], color="#e08a2c", lw=1.4, label="reconstruction")
            ax.fill_between(range(x_te.shape[2]), x_te[idx[j], 0], rec[j, 0], color="#e08a2c", alpha=0.18)
            ax.set_title(f"{c} beat, {te.record[idx[j]]}", fontsize=9, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
            if r == 0 and j == 0:
                ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[len(classes), :])
    for (f, c), h in extras["history"].items():
        if f == 0:
            ax.plot(h["train"], color=COL["ae-" + c], lw=1.4, label=f"{c}: train")
            ax.plot(h["val"], color=COL["ae-" + c], lw=1.4, ls="--", label=f"{c}: validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title("Learning curves, fold 1 (early stopping on held-out patients)", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f"What the autoencoder ({ctx}) reproduces and what it cannot, held-out patients (fold 1)",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--latent", type=int, default=16)
    ap.add_argument("--base", type=int, default=16, help="channels of the first conv layer")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--rr-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cpu / cuda (default: automatic)")
    ap.add_argument("--quick", action="store_true", help="3 folds, 6 epochs: smoke run")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    if args.quick:
        args.k, args.epochs = 3, 6

    table, beats, durations = load_dataset(args.features)
    dev = (table.split.isin(["train", "val"])).to_numpy()
    print(f"{table[dev].record.nunique()} development records, {dev.sum()} beats; test not used\n")
    folds, scores, extras = cross_validate_deep(
        table[dev].reset_index(drop=True), beats[dev], durations, args.k, ("shape", "rhythm"),
        args.latent, args.base, args.epochs, args.batch_size, args.rr_weight, args.seed,
        args.device)
    summ = summarize_deep(folds)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "ae_folds.csv", index=False)
    summ.to_csv(out / "ae_summary.csv", index=False)
    scores.to_csv(out / "ae_scores.csv.gz", index=False)
    comparison_figure(folds, summ, scores, out / "ae_comparison.png")
    reconstruction_figure(extras, out / "ae_reconstructions.png")
    for ctx, (model, _, _) in extras["example"].items():
        save_model(model, out / f"ae_{ctx}_fold1.pt")
    cols = ["model", "auprc", "auprc_se", "auroc", "auroc_V", "auroc_S", "auprc_S"]
    print("\n", summ[cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (ae_summary.csv, ae_comparison.png, ae_reconstructions.png)")


if __name__ == "__main__":
    main()
