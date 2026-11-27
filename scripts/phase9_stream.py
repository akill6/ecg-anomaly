"""Step 5: alarms on long recordings (episodes, false alarms per hour, latency, live-stream mode).

    python scripts/phase9_stream.py --features data/processed --ext data/processed_svdb

The model is fixed in advance (hand features, per-patient normalisation, Isolation Forest, DCT);
nothing is selected here. It is fitted on the development records and scored on MIT-BIH DS2 and
SVDB (neither is an untouched test set any more, see README). Two normalisations are compared:
`offline` (median / IQR of the whole record) and `causal` (only the previous 300 beats, which is
what a live stream can do). Writes results/stream_summary.csv, stream_curves.csv,
stream_records.csv and stream_report.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.evaluate import evaluate_stream

COL = {"offline": "#3b6fb6", "causal": "#e08a2c"}


def figure(summ, curves, path):
    sets = list(curves.dataset.unique())
    fig, axes = plt.subplots(1, len(sets) + 1, figsize=(5.4 * (len(sets) + 1), 5.0))
    for ax, name in zip(axes, sets):
        for norm, c in COL.items():
            d = curves[(curves.dataset == name) & (curves.norm == norm)]
            d = d[d.false_episodes_per_hour > 0].sort_values("thr", ascending=False)
            ax.plot(d.false_episodes_per_hour, d.sens_episode, color=c, lw=2, label=f"{norm}")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("false alarm episodes per hour")
        ax.set_ylabel("episode sensitivity")
        ax.set_title(name, loc="left", fontsize=11)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, title="normalisation")
    ax = axes[-1]
    mid = sorted(summ.target_per_h.unique())[len(summ.target_per_h.unique()) // 2]
    d = summ[(summ.target_per_h == mid) & (summ.norm == "causal")]
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.false_beats_per_hour, 0.4, color="#9aa5b1", label="alarmed beats")
    ax.bar(x + 0.2, d.false_episodes_per_hour, 0.4, color=COL["causal"], label="alarm episodes")
    ax.set_xticks(x, d.dataset, fontsize=9)
    ax.set_ylabel(f"false alarms per hour (causal, target {mid:g} episodes/h)")
    ax.set_title("Merging beats into episodes", loc="left", fontsize=11)
    ax.set_ylim(0, max(d.false_beats_per_hour.max(), 1) * 1.25)
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Alarms on long recordings (S, V, F vs the rest; false detections count as false)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None, help="folder with the SVDB feature table")
    ap.add_argument("--targets", type=float, nargs="*", default=[2, 10, 30],
                    help="false alarm episodes per hour")
    ap.add_argument("--gap", type=float, default=3.0, help="beats closer than this form one episode [s]")
    ap.add_argument("--tol", type=float, default=2.0, help="matching tolerance [s]")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    sets = {"MIT-BIH DS2": (table[table.split == "test"].reset_index(drop=True), durations)}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        sets["SVDB"] = (ext.reset_index(drop=True), ext_dur)
    summ, curves, recs = evaluate_stream(dev, durations, sets, targets=tuple(args.targets),
                                         gap_s=args.gap, tol_s=args.tol)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "stream_summary.csv", index=False)
    curves.to_csv(out / "stream_curves.csv", index=False)
    recs.to_csv(out / "stream_records.csv", index=False)
    figure(summ, curves, out / "stream_report.png")
    cols = ["dataset", "norm", "target_per_h", "target_met", "false_episodes_per_hour",
            "false_beats_per_hour", "sens_episode", "sens_episode_V", "sens_episode_S", "sens_beat",
            "latency_run_median_s", "latency_run_p90_s", "runs_detected",
            "transfer_false_episodes_per_hour", "transfer_sens_episode"]
    print(summ[cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (stream_summary.csv, stream_curves.csv, stream_records.csv, stream_report.png)")


if __name__ == "__main__":
    main()
