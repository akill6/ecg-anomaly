"""Find anomalies in one recording (no Streamlit needed).

    python scripts/detect.py --record 119 --data-dir data/raw/mitdb --transform haar --target 10
    python scripts/detect.py --signal my_ecg.csv --fs 250 --transform dct

The model is fitted on the development records of --features (no labels used). A recording with
reference annotations (a PhysioNet record) is also scored against them. Writes
results/demo/<name>_episodes.csv and <name>.png (the busiest 30 s).
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from ecg_anomaly.data import load_record
from ecg_anomaly.demo import analyze, annotate, evaluate_annotated, fit_detector, plot_alarms, plot_overview
from ecg_anomaly.features import TRANSFORMS, load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed", help="development feature table")
    ap.add_argument("--record", help="PhysioNet record name (with annotations)")
    ap.add_argument("--data-dir", default="data/raw/mitdb")
    ap.add_argument("--signal", help=".npy or .csv with one column of ECG samples")
    ap.add_argument("--fs", type=float, default=250.0, help="sampling rate of --signal")
    ap.add_argument("--transform", choices=TRANSFORMS, default="dct")
    ap.add_argument("--target", type=float, default=10.0, help="wanted false alarm episodes per hour")
    ap.add_argument("--out-dir", default="results/demo")
    args = ap.parse_args()
    if bool(args.record) == bool(args.signal):
        raise SystemExit("give exactly one of --record or --signal")

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, args.transform)
    print(f"fitted on {det.n_beats} development beats, transform {args.transform}")

    rec = None
    if args.record:
        rec = load_record(args.record, args.data_dir, target_fs=250.0)
        signal, fs, name = rec.signal, rec.fs, args.record
    else:
        p = Path(args.signal)
        signal = np.load(p) if p.suffix == ".npy" else np.loadtxt(p, delimiter=",", ndmin=1)
        signal, fs, name = np.asarray(signal, dtype=float).ravel(), args.fs, p.stem
    res = analyze(det, signal, fs, args.target, record=name)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.episodes.to_csv(out / f"{name}_episodes.csv", index=False)
    if res.af_episodes is not None:
        res.af_episodes.to_csv(out / f"{name}_irregular_rhythm.csv", index=False)
    print(f"{len(signal) / fs / 60:.1f} min, {len(res.table)} beats, threshold {res.thr:.3f}: "
          f"{len(res.episodes)} alarm episodes ({res.episodes_per_hour:.1f} per hour, "
          f"{int(res.table.alarm.sum())} alarmed beats)")
    for a, b in res.skipped:
        print(f"NOT ANALYSED (no reliable signal): {a:.0f} - {b:.0f} s")
    if len(res.episodes):
        print(f"{int(res.episodes.noisy.sum())} of them lie in a noisy stretch (noisy = True): "
              "look at the signal before trusting them (they are not removed)")
    print(res.episodes.head(15).round(2).to_string(index=False))
    if res.af_episodes is not None and len(res.af_episodes):
        print(f"\nirregular rhythm (possible atrial fibrillation): {len(res.af_episodes)} episodes, "
              f"{res.af_episodes.duration.sum() / 60:.1f} min in total")
        print(res.af_episodes.head(10).round(1).to_string(index=False))
    if rec is not None:
        m = evaluate_annotated(annotate(res, rec), len(signal) / fs)
        print(f"\nagainst the annotations: {m['detected']} of {m['episodes']} anomaly episodes found "
              f"({m['sens_episode']:.0%}), false alarm episodes {m['false_episodes_per_hour']:.1f} per hour")
    start = 0.0
    ep = res.episodes
    pick = ep[~ep.noisy] if len(ep) and (~ep.noisy).any() else ep    # a window with real alarms, not noise
    if len(pick):
        win = np.floor(pick.start.to_numpy() / 30).astype(int)
        start = float(np.bincount(win).argmax() * 30)
    fig = plot_alarms(signal, fs, res, start, 30,
                      None if rec is None else rec.ann_samples,
                      None if rec is None else rec.ann_symbols)
    fig.savefig(out / f"{name}.png", dpi=150)
    plot_overview(res, len(signal) / fs).savefig(out / f"{name}_overview.png", dpi=150)
    print(f"\nSaved to {out}/ ({name}_episodes.csv, {name}.png = the 30 s with most alarms, "
          f"{name}_overview.png = the whole recording)")


if __name__ == "__main__":
    main()
