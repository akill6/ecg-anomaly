"""Step 4d: does the autoencoder improve with more (unlabeled) patients and several seeds?

    python scripts/research/phase8_more_data.py --features data/processed --extra data/processed_svdb

Patient-wise CV on DS1. The training part of every fold is optionally joined by unlabeled beats
of SVDB (labels never used) and several networks with different random seeds are averaged. The
control "hand+extra" gives the hand-feature model the same extra data. MIT-BIH DS2 is NOT used.
The run is slow (several hours on a CPU): every fold is saved as soon as it is done, and a
repeated command continues with the missing folds (--fresh starts over).
Writes results/ae3_folds.csv, ae3_summary.csv, ae3_comparison.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_anomaly.deep.more_data import prepare, run_fold
from ecg_anomaly.features import load_dataset


def summarize(folds):
    g = folds.groupby("model")
    metrics = [c for c in folds.columns if c not in ("model", "fold")]
    out = g[metrics].mean()
    for m in ("auprc", "auroc", "sens@100fa"):
        out[f"{m}_se"] = g[m].std() / np.sqrt(g[m].count())
    return out.sort_values("auprc", ascending=False).reset_index()


def figure(summ, k, seeds, path):
    s = summ.set_index("model")
    groups = [("Reference", ["hand", "hand+extra"], "#3b6fb6"),
              ("Autoencoder code alone", [m for m in s.index if m.startswith("ae[")], "#e08a2c"),
              ("Hand + autoencoder code", [m for m in s.index if m.startswith("hand+ae[")], "#3a9d78")]
    order = [(m, c) for _, ms, c in groups for m in sorted(ms, key=lambda x: (x.split("[")[0] != x, x))]
    order = [(m, c) for m, c in order if m in s.index]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    for ax, (m, se, title) in zip(axes, [("auprc", "auprc_se", "AUPRC (all anomalies)"),
                                         ("sens@100fa", "sens@100fa_se", "Sensitivity @100 false alarms/h"),
                                         ("auroc", "auroc_se", "AUROC (all anomalies)")]):
        y = np.arange(len(order))[::-1]
        ax.barh(y, [s.loc[o, m] for o, _ in order], 0.7, color=[c for _, c in order],
                xerr=[s.loc[o, se] for o, _ in order], capsize=3, error_kw={"lw": 1, "ecolor": "#444"})
        ax.axvline(s.loc["hand", m], color="#3b6fb6", lw=1, ls="--", alpha=0.7)
        ax.set_yticks(y, [o for o, _ in order], fontsize=8)
        ax.set_title(title, fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in groups]
    fig.legend(handles, [g for g, _, _ in groups], frameon=False, fontsize=9, ncol=3, loc="lower center")
    fig.suptitle(f"More patients and several seeds: patient-wise {k}-fold CV on DS1  "
                 f"(s1: one network, s{seeds}: mean of {seeds}; dashed: hand features; "
                 "error bars: standard error over folds)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--extra", default="data/processed_svdb", help="unlabeled extra database")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--per-record", type=int, default=600, help="extra beats taken per record")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="only these folds (0-based)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="3 folds, 2 seeds, 4 epochs, 150 beats/record")
    ap.add_argument("--fresh", action="store_true", help="ignore saved folds and start over")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    if args.quick:
        args.k, args.seeds, args.epochs, args.per_record = 3, 2, 4, 150
        if args.out_dir == "results":
            args.out_dir = "results/ae3_quick"          # never mix with the full run

    table, beats, durations = load_dataset(args.features)
    dev = table.split.isin(["train", "val"]).to_numpy()
    ex_table, ex_beats, _ = load_dataset(args.extra)
    print(f"{table[dev].record.nunique()} development records ({dev.sum()} beats); "
          f"extra: {ex_table.record.nunique()} records, labels not used; DS2 not used\n")
    ctx = prepare(table[dev].reset_index(drop=True), beats[dev], durations, ex_table, ex_beats,
                  args.k, args.per_record, args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "ae3_folds.csv"
    done = pd.DataFrame()
    cfg = {"k": args.k, "seeds": args.seeds, "latent": args.latent, "epochs": args.epochs,
           "per_record": args.per_record, "seed": args.seed, "extra": args.extra}
    cfg_path = out / "ae3_config.json"
    if csv.exists() and not args.fresh:
        old = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
        if old != cfg:
            raise SystemExit(f"{csv} was made with other settings ({old}). "
                             "Run with --fresh or another --out-dir.")
    if args.fresh and csv.exists():
        csv.unlink()
    cfg_path.write_text(json.dumps(cfg))
    if csv.exists():
        done = pd.read_csv(csv)
        print(f"continuing: folds already done {sorted(done.fold.unique().tolist())}")
    for f in (args.folds if args.folds is not None else range(args.k)):
        if len(done) and f in set(done.fold):
            continue
        rows, _ = run_fold(ctx, f, args.seeds, args.latent, epochs=args.epochs, device=args.device)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(csv, index=False)          # saved after every fold
        print(f"fold {f + 1}/{args.k} saved to {csv}\n")
    if done.fold.nunique() < args.k:
        print(f"{done.fold.nunique()} of {args.k} folds done; run the same command again to continue.")
    summ = summarize(done)
    summ.to_csv(out / "ae3_summary.csv", index=False)
    figure(summ, done.fold.nunique(), args.seeds, out / "ae3_comparison.png")
    cols = ["model", "auprc", "auprc_se", "auroc", "auroc_S", "auprc_S", "sens@100fa"]
    print("\n", summ[cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (ae3_summary.csv, ae3_comparison.png)")


if __name__ == "__main__":
    main()
