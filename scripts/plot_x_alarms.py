"""Step 8b: what are the alarmed beats without an annotation (class X)? Look at them.

    python scripts/plot_x_alarms.py --record 14149 --data-dir data/raw/ltdb --hours 4
    python scripts/plot_x_alarms.py --record 860 --data-dir data/raw/svdb --hours 0.5

Draws n random alarms on X beats (red triangle = alarmed detection without annotation, grey
triangles = annotated beats, with their letters) in --win seconds of the recording. Decide by eye:
a real beat that the annotator skipped, or noise taken for a beat. The model is not changed.
Writes results/x_alarms_<record>.png and prints how many X alarms lie in the shown part.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def x_alarm_figure(res, rec, signal, n=12, win_s=6.0, seed=0):
    t = res.table
    x = t[(t.cls == "X") & t.alarm]
    fs = rec.fs
    if x.empty:
        return None, 0
    rng = np.random.default_rng(seed)
    pick = x.iloc[np.sort(rng.choice(len(x), min(n, len(x)), replace=False))]
    cols = 3
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 2.6 * rows), squeeze=False)
    for ax, (_, r) in zip(axes.ravel(), pick.iterrows()):
        a, b = max(0.0, r.time_s - win_s / 2), r.time_s + win_s / 2
        i, j = int(a * fs), int(min(len(signal), b * fs))
        tt = np.arange(i, j) / fs
        ax.plot(tt, signal[i:j], lw=0.8, color="#333")
        ann = (rec.ann_samples >= i) & (rec.ann_samples < j)
        for s, sym in zip(rec.ann_samples[ann], rec.ann_symbols[ann]):
            ax.plot(s / fs, signal[s], "v", color="#999", ms=5)
            ax.text(s / fs, signal[i:j].max(), sym, ha="center", fontsize=7, color="#666")
        k = int(round(r.time_s * fs))
        ax.plot(r.time_s, signal[min(k, len(signal) - 1)], "v", color="#c0392b", ms=8)
        ax.set_title(f"{r.time_s:.1f} s", fontsize=8, loc="left")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.tight_layout()
    return fig, len(x)


def main() -> None:
    from ecg_anomaly.data import load_record
    from ecg_anomaly.demo import analyze, annotate, fit_detector, threshold_for
    from ecg_anomaly.features import load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--target", type=float, default=10.0)
    ap.add_argument("--hours", type=float, default=None, help="only the first N hours")
    ap.add_argument("--start", type=float, default=0.0, help="start of the analysed part [hours]")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--win", type=float, default=6.0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, "dct")
    thr = threshold_for(det, args.target)
    rec = load_record(args.record, args.data_dir, target_fs=250.0)
    a = int(args.start * 3600 * rec.fs)
    b = len(rec.signal) if args.hours is None else a + int(args.hours * 3600 * rec.fs)
    sig = rec.signal[a:b]
    rec.ann_samples = rec.ann_samples - a                  # shift the annotations to the part
    keep = (rec.ann_samples >= 0) & (rec.ann_samples < len(sig))
    rec.ann_samples, rec.ann_symbols = rec.ann_samples[keep], rec.ann_symbols[keep]
    res = annotate(analyze(det, sig, rec.fs, thr=thr, record=args.record), rec)
    fig, n_x = x_alarm_figure(res, rec, sig, args.n, args.win)
    if fig is None:
        raise SystemExit("no alarmed beats without an annotation in the analysed part")
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"x_alarms_{args.record}.png", dpi=130)
    print(f"(times in the figure are counted from {args.start:g} h)")
    print(f"{n_x} alarmed X beats in {len(sig) / rec.fs / 3600:.2f} h; saved "
          f"{out}/x_alarms_{args.record}.png")


if __name__ == "__main__":
    main()
