"""Step 4c: ONE comparison of hand features vs hand features + autoencoder latent code.

    python scripts/research/phase7_final_ae.py --features data/processed --ext data/processed_svdb

Fits both on the development records (DS1) without labels and scores MIT-BIH DS2 and (if given)
SVDB. Neither set is untouched (both were looked at while building the earlier models), so read
the result as a confirmation of the cross-validation, not as a clean test. Both models are
reported whatever the outcome. A lock file stops repeated looks; re-running needs --force.
Writes results/final_ae_results.csv, final_ae_report.md, final_ae_report.png.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_anomaly.deep.final import evaluate_final_ae
from ecg_anomaly.features import load_dataset

COL = {"hand": "#3b6fb6", "hand+ae": "#3a9d78"}
LABEL = {"hand": "Hand features", "hand+ae": "Hand + autoencoder code"}
METRICS = [("sens_all@30", "Sensitivity\n@30 FA/h"), ("sens_all@100", "Sensitivity\n@100 FA/h"),
           ("auprc", "AUPRC"), ("auroc", "AUROC")]
DELTAS = [("sens@30", "Sensitivity @30 FA/h"), ("sens@100", "Sensitivity @100 FA/h"),
          ("sensS@100", "S sensitivity @100 FA/h"), ("auprc", "AUPRC"), ("auroc", "AUROC")]


def figure(res, path):
    sets = list(res.dataset.unique())
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, ds in zip(axes[:2], sets):
        sub = res[res.dataset == ds].set_index("model")
        x = np.arange(len(METRICS))
        for i, m in enumerate(("hand", "hand+ae")):
            ax.bar(x + (i - 0.5) * 0.38, [sub.loc[m, k] for k, _ in METRICS], 0.36,
                   color=COL[m], label=LABEL[m])
        ax.set_xticks(x, [n for _, n in METRICS], fontsize=8.5)
        ax.set_ylim(0, 1)
        ax.set_title(f"{ds}\n({int(sub.patients.iloc[0])} patients)", fontsize=10.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    ax = axes[2]
    pal = ["#e08a2c", "#9a5fb4"]
    for j, ds in enumerate(sets):
        r = res[(res.dataset == ds) & (res.model == "hand+ae")].iloc[0]
        y = np.arange(len(DELTAS))[::-1] + (0.15 if j == 0 else -0.15)
        d = np.array([r[f"d_{k}"] for k, _ in DELTAS])
        lo = np.array([r[f"d_{k}_lo"] for k, _ in DELTAS])
        hi = np.array([r[f"d_{k}_hi"] for k, _ in DELTAS])
        ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="o", color=pal[j], capsize=3, lw=1.3,
                    label=ds)
    ax.axvline(0, color="#444", lw=1)
    ax.set_yticks(np.arange(len(DELTAS))[::-1], [n for _, n in DELTAS], fontsize=9)
    ax.set_xlabel("difference: (hand + autoencoder) - hand")
    ax.set_title("Paired difference with 95 % CI\n(same patients resampled for both models)",
                 fontsize=10.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Does the autoencoder code add to the hand features? One comparison on data "
                 "not used for fitting (neither set untouched)", fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None, help="folder with the SVDB feature table")
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    lock = out / "final_ae_done.lock"
    if lock.exists() and not args.force:
        raise SystemExit(f"Already done ({lock.read_text(encoding='utf8')}). Use --force only if "
                         "you accept that repeated looks turn these data into a tuning set.")
    table, beats, durations = load_dataset(args.features)
    dev = table.split.isin(["train", "val"]).to_numpy()
    te = (table.split == "test").to_numpy()
    eval_sets = {"MIT-BIH DS2": (table[te].reset_index(drop=True), beats[te], durations)}
    if args.ext:
        et, eb, ed = load_dataset(args.ext)
        eval_sets["SVDB (external)"] = (et.reset_index(drop=True), eb, ed)
    res, scores, hist = evaluate_final_ae(
        table[dev].reset_index(drop=True), beats[dev], eval_sets, args.latent, epochs=args.epochs,
        seed=args.seed, device=args.device, n_boot=args.n_boot)

    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "final_ae_results.csv", index=False)
    np.savez_compressed(out / "final_ae_scores.npz", **{f"{d}|{m}": v for (d, m), v in scores.items()})
    figure(res, out / "final_ae_report.png")
    lock.write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf8")
    show = ["dataset", "model", "sens_all@30", "sens_all@100", "auprc", "auroc"]
    print(res[show].round(3).to_string(index=False))
    for _, d in res[res.model == "hand+ae"].iterrows():
        print(f"\n{d.dataset}: paired difference (hand+ae minus hand), 95 % CI, share of resamples better")
        for k, name in DELTAS:
            print(f"  {name:26s} {d[f'd_{k}']:+.3f} ({d[f'd_{k}_lo']:+.3f} to {d[f'd_{k}_hi']:+.3f})"
                  f"  better in {d[f'p_better_{k}']:.0%}")
    print(f"\nSaved to {out}/ (final_ae_results.csv, final_ae_report.png). Locked: {lock}")


if __name__ == "__main__":
    main()
