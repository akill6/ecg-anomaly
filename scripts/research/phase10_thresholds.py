"""Step 5b: can the alarm threshold be made per-record / deployable?

    python scripts/research/phase10_thresholds.py --features data/processed --ext data/processed_svdb

Compares (live-stream normalisation `causal` for all):
  raw     one pooled threshold on the model score (as in step 5)
  burnin  scores standardised with the first --burn minutes of each record (works on a live stream)
  rank    equal alarm budget per record (needs the whole record: offline reference)
Everything is evaluated on the beats AFTER the burn-in. DS2 and SVDB are not untouched test sets.
Writes results/thresholds_summary.csv, thresholds_curves.csv, thresholds_records.csv, thresholds.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.thresholds import evaluate_thresholds

COL = {"raw": "#3b6fb6", "burnin": "#e08a2c", "rank": "#3a9d78"}
LABEL = {"raw": "raw (one threshold)", "burnin": "burn-in standardised (live)",
         "rank": "equal budget per record (offline)"}


def figure(summ, curves, burn_min, path, target=10):
    sets = list(curves.dataset.unique())
    fig, axes = plt.subplots(1, len(sets) + 1, figsize=(5.4 * (len(sets) + 1), 5.0))
    for ax, name in zip(axes, sets):
        for m, c in COL.items():
            d = curves[(curves.dataset == name) & (curves.method == m)]
            d = d[d.false_episodes_per_hour > 0].sort_values("thr", ascending=False)
            ax.plot(d.false_episodes_per_hour, d.sens_episode, color=c, lw=2, label=LABEL[m])
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("false alarm episodes per hour")
        ax.set_ylabel("episode sensitivity")
        ax.set_title(name, loc="left", fontsize=11)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[-1]
    d = summ[summ.target_per_h == target]
    w = 0.26
    for i, m in enumerate(COL):
        v = [d[(d.dataset == s) & (d.method == m)].transfer_ratio.iloc[0] for s in sets]
        ax.bar(np.arange(len(sets)) + (i - 1) * w, v, w, color=COL[m], label=LABEL[m])
    ax.axhline(1, color="#444", lw=1, ls="--")
    ax.set_xticks(np.arange(len(sets)), sets)
    ax.set_ylabel(f"obtained / wanted false episodes per hour (wanted {target})")
    ax.set_title("Threshold fixed on development data", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Threshold strategies, evaluated after a {burn_min:g} min burn-in "
                 "(dashed: threshold transfers perfectly)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--burn", type=float, default=5.0, help="burn-in [min]")
    ap.add_argument("--targets", type=float, nargs="*", default=[2, 10, 30])
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    sets = {"MIT-BIH DS2": (table[table.split == "test"].reset_index(drop=True), durations)}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        sets["SVDB"] = (ext.reset_index(drop=True), ext_dur)
    summ, curves, recs = evaluate_thresholds(dev, durations, sets, burn_min=args.burn,
                                             targets=tuple(args.targets))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "thresholds_summary.csv", index=False)
    curves.to_csv(out / "thresholds_curves.csv", index=False)
    recs.to_csv(out / "thresholds_records.csv", index=False)
    mid = sorted(args.targets)[len(args.targets) // 2]
    figure(summ, curves, args.burn, out / "thresholds.png", mid)
    cols = ["dataset", "method", "target_per_h", "oracle_sens_episode", "oracle_sens_episode_S",
            "transfer_false_per_hour", "transfer_sens_episode", "records_over_3x",
            "record_p90_false_per_hour"]
    print(summ[cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (thresholds_summary.csv, thresholds_curves.csv, thresholds_records.csv, thresholds.png)")


if __name__ == "__main__":
    main()
