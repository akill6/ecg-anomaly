"""Step 5c: fix the two weak points of the first threshold (in-sample, single forest).

    python scripts/research/phase11_calibration.py --features data/processed --ext data/processed_svdb

Four variants (live-stream normalisation `causal`): one Isolation Forest or an ensemble of
--seeds forests, threshold read from in-sample or patient-wise out-of-fold development scores.
Shows whether the false alarm rate on new patients gets closer to the wanted one and whether the
ensemble raises sensitivity. DS2 and SVDB are not untouched test sets. Takes a few minutes.
Writes results/calibration_summary.csv and calibration.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.calibration import evaluate_calibration

COL = {"in-sample": "#9aa5b1", "out-of-fold": "#3a9d78"}


def figure(res, path, target=10):
    d = res[res.target_per_h == target]
    sets = list(d.dataset.unique())
    variants = [(f, h) for f in d.forest.unique() for h in ("in-sample", "out-of-fold")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    w = 0.8 / len(variants)
    for ax, col, title in ((axes[0], "transfer_ratio",
                            f"False alarm episodes obtained / wanted (wanted {target}/h)"),
                           (axes[1], "transfer_sens_episode",
                            f"Episode sensitivity with the transferred threshold (wanted {target}/h)")):
        for i, (f, h) in enumerate(variants):
            v = [d[(d.dataset == s) & (d.forest == f) & (d.threshold_from == h)][col].iloc[0] for s in sets]
            ax.bar(np.arange(len(sets)) + (i - (len(variants) - 1) / 2) * w, v, w, color=COL[h],
                   hatch="" if f == "single" else "//", edgecolor="white", label=f"{f}, threshold from {h}")
        ax.set_xticks(np.arange(len(sets)), sets)
        ax.set_title(title, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(1, color="#444", lw=1, ls="--")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--targets", type=float, nargs="*", default=[2, 10, 30])
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    sets = {"MIT-BIH DS2": (table[table.split == "test"].reset_index(drop=True), durations)}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        sets["SVDB"] = (ext.reset_index(drop=True), ext_dur)
    res = evaluate_calibration(dev, durations, sets, n_seeds=args.seeds, targets=tuple(args.targets))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "calibration_summary.csv", index=False)
    mid = sorted(args.targets)[len(args.targets) // 2]
    figure(res, out / "calibration.png", mid)
    cols = ["dataset", "forest", "threshold_from", "target_per_h", "oracle_sens_episode",
            "transfer_false_per_hour", "transfer_ratio", "transfer_sens_episode"]
    print(res[cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (calibration_summary.csv, calibration.png)")


if __name__ == "__main__":
    main()
