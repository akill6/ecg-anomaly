"""Step 5e: are the "false" alarms really abnormal rhythms (atrial fibrillation, tachycardia, ...)?

    python scripts/research/phase13_rhythm.py --features data/processed --data-dir data/raw/mitdb \
        --ext data/processed_svdb --ext-data-dir data/raw/svdb

Uses the model and threshold of the demo (ensemble of 5 forests, out-of-fold threshold for
--target false episodes per hour). Reads the rhythm annotations of the records (labels are used
only to evaluate) and sorts every alarm episode into: beat anomaly / abnormal rhythm / false.
Takes a few minutes. Writes results/rhythm_episodes.csv, rhythm_summary.csv,
rhythm_coverage.csv and rhythm.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.calibration import deployed_scores
from ecg_anomaly.stream.rhythm import classify_alarm_episodes, load_rhythms, rhythm_coverage

CAT = {"beat anomaly": "#3a9d78", "abnormal rhythm": "#e08a2c", "false": "#9aa5b1"}


def figure(summ, cov, path):
    sets = list(summ.dataset.unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    bottom = np.zeros(len(sets))
    for c, col in CAT.items():
        v = np.array([summ[(summ.dataset == s) & (summ.category == c)].per_hour.sum() for s in sets])
        ax.bar(sets, v, 0.55, bottom=bottom, color=col, label=c)
        bottom += v
    ax.set_ylabel("alarm episodes per hour")
    ax.set_title("What the alarm episodes are", loc="left", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    g = cov.groupby("rhythm").agg(n=("beats", "size"), inside=("alarm_share", "median"),
                                  outside=("alarm_share_normal_rhythm", "median"))
    g = g[g.n >= 3].sort_values("inside", ascending=False)
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.inside, 0.4, color=CAT["abnormal rhythm"], label="inside the abnormal rhythm")
    ax.bar(x + 0.2, g.outside, 0.4, color=CAT["false"], label="same records, normal rhythm")
    ax.set_xticks(x, [f"{r}\n(n={n})" for r, n in zip(g.index, g.n)], fontsize=8)
    ax.set_ylabel("share of beats that alarm (median)")
    ax.set_title("Alarm density by rhythm", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--data-dir", default="data/raw/mitdb")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--ext-data-dir", default="data/raw/svdb")
    ap.add_argument("--target", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    sets = {"MIT-BIH DS2": (table[table.split == "test"].reset_index(drop=True), durations)}
    dirs = {"MIT-BIH DS2": args.data_dir}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        sets["SVDB"] = (ext.reset_index(drop=True), ext_dur)
        dirs["SVDB"] = args.ext_data_dir
    scores, thr = deployed_scores(dev, durations, sets, n_seeds=args.seeds, target=args.target)
    print(f"threshold {thr:.4f} (out-of-fold, {args.target:g} false episodes/h wanted)")

    eps, summ, covs = [], [], []
    for name, (tab, dur) in sets.items():
        rh = {r: load_rhythms(r, dirs[name]) for r in tab.record.unique()}
        e = classify_alarm_episodes(tab, scores[name], thr, rh).assign(dataset=name)
        hours = sum(dur[r] for r in tab.record.unique()) / 3600.0
        eps.append(e)
        for cat in CAT:
            n = int((e.category == cat).sum())
            summ.append({"dataset": name, "category": cat, "episodes": n, "per_hour": n / hours,
                         "share": n / max(len(e), 1)})
        covs.append(rhythm_coverage(tab, scores[name], thr, rh).assign(dataset=name))
    eps, summ, cov = pd.concat(eps), pd.DataFrame(summ), pd.concat(covs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eps.to_csv(out / "rhythm_episodes.csv", index=False)
    summ.to_csv(out / "rhythm_summary.csv", index=False)
    cov.to_csv(out / "rhythm_coverage.csv", index=False)
    figure(summ, cov, out / "rhythm.png")
    print(summ.round(3).to_string(index=False))
    f = eps[eps.category == "abnormal rhythm"].groupby(["dataset", "rhythm"]).size()
    print("\nepisodes counted as 'abnormal rhythm' by rhythm type:\n", f.to_string())
    print("\nrecords with most 'abnormal rhythm' episodes:\n",
          eps[eps.category == "abnormal rhythm"].groupby(["dataset", "record"]).size()
          .sort_values(ascending=False).head(10).to_string())
    print(f"\nSaved to {out}/ (rhythm_episodes.csv, rhythm_summary.csv, rhythm_coverage.csv, rhythm.png)")


if __name__ == "__main__":
    main()
