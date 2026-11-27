"""Step 5f: rhythm-level detector for atrial fibrillation (RR irregularity in 30 s windows).

    python scripts/phase14_af.py --features data/processed --data-dir data/raw/mitdb \
        --ext data/processed_svdb --ext-data-dir data/raw/svdb

Fitted without labels on the development windows (MIT-BIH DS1); the threshold is fixed on the
development records (out-of-fold scores) for --target false alarm episodes per hour. DS2 (and SVDB
where it has rhythm annotations) are then scored once. Rhythm annotations are used only to
evaluate. Takes a few minutes. Writes results/af_summary.csv and af.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.af import rr_windows
from ecg_anomaly.stream.af_eval import evaluate_af
from ecg_anomaly.stream.rhythm import load_rhythms

COL = {"development (out-of-fold)": "#9aa5b1", "MIT-BIH DS2": "#3b6fb6", "SVDB": "#e08a2c"}


def rhythms_of(records, data_dir):
    out = {}
    for r in records:
        try:
            out[r] = load_rhythms(r, data_dir)
        except Exception as e:                      # missing file / no annotations
            print(f"  no rhythm annotations for {r}: {e}")
    return out


def figure(res, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    methods = list(res.method.unique())
    sets = [s for s in COL if s in set(res.dataset)]
    w = 0.8 / len(sets)
    for ax, col, title in ((axes[0], "auprc", "Window AUPRC (AF vs normal rhythm)"),
                           (axes[1], "af_interval_sens", "AF intervals detected (>= 30 s)"),
                           (axes[2], "false_per_hour", "False alarm episodes per hour")):
        for i, s in enumerate(sets):
            v = [res[(res.dataset == s) & (res.method == m)][col].iloc[0] for m in methods]
            ax.bar(np.arange(len(methods)) + (i - (len(sets) - 1) / 2) * w, v, w, color=COL[s], label=s)
        ax.set_xticks(np.arange(len(methods)), methods, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--data-dir", default="data/raw/mitdb")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--ext-data-dir", default="data/raw/svdb")
    ap.add_argument("--target", type=float, default=2.0, help="false alarm episodes per hour")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)

    def block(tab, dur, data_dir):
        w = rr_windows(tab, dur)
        return w, rhythms_of(tab.record.unique(), data_dir), dur

    dev = block(table[table.split.isin(["train", "val"])], durations, args.data_dir)
    sets = {"MIT-BIH DS2": block(table[table.split == "test"], durations, args.data_dir)}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        sets["SVDB"] = block(ext, ext_dur, args.ext_data_dir)
    print({n: len(b[0]) for n, b in {"dev": dev, **sets}.items()}, "windows")
    res = evaluate_af(dev, sets, target_per_hour=args.target)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "af_summary.csv", index=False)
    figure(res, out / "af.png")
    cols = ["dataset", "method", "af_windows", "auroc", "auprc", "window_sens", "af_intervals",
            "af_intervals_detected", "false_per_hour", "other_rhythm_per_hour"]
    print(res[cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (af_summary.csv, af.png)")


if __name__ == "__main__":
    main()
