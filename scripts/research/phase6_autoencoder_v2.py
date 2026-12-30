"""Step 4b: can the autoencoder be made better? (patient-wise CV on DS1, labels unused)

    python scripts/research/phase6_autoencoder_v2.py --features data/processed

Compares the hand-feature model with the plain autoencoder and with four improvements:
denoising + trimmed training, per-patient error calibration, latent code + Isolation Forest,
and hand features + latent code together (see src/ecg_anomaly/deep/improve.py).
Development records only. Writes results/ae2_folds.csv, ae2_summary.csv, ae2_comparison.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_anomaly.deep.evaluate import summarize_deep
from ecg_anomaly.deep.improve import cross_validate_improved
from ecg_anomaly.features import load_dataset

GROUPS = [("Reference", ["hand"], "#3b6fb6"),
          ("Plain autoencoder", ["ae", "ae+cal", "ae-latent", "hand+ae-latent"], "#e08a2c"),
          ("Robust autoencoder", ["ae-robust", "ae-robust+cal", "ae-robust-latent",
                                  "hand+ae-robust-latent"], "#3a9d78")]


def figure(summ, k, path):
    s = summ.set_index("model")
    order = [(m, c) for _, ms, c in GROUPS for m in ms if m in s.index]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, (m, se, title) in zip(axes, [("auprc", "auprc_se", "AUPRC (all anomalies)"),
                                         ("auprc_S", None, "AUPRC, S beats"),
                                         ("auroc", "auroc_se", "AUROC (all anomalies)")]):
        y = np.arange(len(order))[::-1]
        ax.barh(y, [s.loc[o, m] for o, _ in order], 0.7, color=[c for _, c in order],
                xerr=[s.loc[o, se] for o, _ in order] if se else None, capsize=3,
                error_kw={"lw": 1, "ecolor": "#444"})
        ax.axvline(s.loc["hand", m], color="#3b6fb6", lw=1, ls="--", alpha=0.7)
        ax.set_yticks(y, [o for o, _ in order], fontsize=8.5)
        ax.set_title(title, fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in GROUPS]
    fig.legend(handles, [g for g, _, _ in GROUPS], frameon=False, fontsize=9, ncol=3,
               loc="lower center")
    fig.suptitle(f"Can the autoencoder be improved? Patient-wise {k}-fold CV on DS1 "
                 "(dashed line: hand features; error bars: standard error over folds)",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--finetune-epochs", type=int, default=15)
    ap.add_argument("--noise", type=float, default=0.05, help="input noise of the denoising AE")
    ap.add_argument("--trim", type=float, default=0.10, help="share of beats dropped per record")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true", help="3 folds, 5+3 epochs: smoke run")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    if args.quick:
        args.k, args.epochs, args.finetune_epochs = 3, 5, 3

    table, beats, durations = load_dataset(args.features)
    dev = table.split.isin(["train", "val"]).to_numpy()
    print(f"{table[dev].record.nunique()} development records, {dev.sum()} beats; test not used\n")
    folds, scores = cross_validate_improved(
        table[dev].reset_index(drop=True), beats[dev], durations, args.k, args.latent,
        epochs=args.epochs, finetune_epochs=args.finetune_epochs, noise=args.noise,
        trim=args.trim, seed=args.seed, device=args.device)
    summ = summarize_deep(folds)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "ae2_folds.csv", index=False)
    summ.to_csv(out / "ae2_summary.csv", index=False)
    figure(summ, args.k, out / "ae2_comparison.png")
    cols = ["model", "auprc", "auprc_se", "auroc", "auroc_V", "auroc_S", "auprc_S"]
    print("\n", summ[cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (ae2_summary.csv, ae2_comparison.png)")


if __name__ == "__main__":
    main()
