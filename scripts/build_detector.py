"""Fit the detector once and save it, so that the app starts in seconds.

    python scripts/build_detector.py --features data/processed --out models
    python scripts/build_detector.py --transform haar --out models

Writes models/detector_<transform>.pkl for every transform asked (default: all four; each takes
1-2 minutes). Labels are not used for the fit; they are only used for the false-alarm table of the
threshold. The files are pickles: load only files you built yourself.
"""

import argparse
import time
from pathlib import Path

from ecg_anomaly.demo import fit_detector
from ecg_anomaly.demo.store import save_detector
from ecg_anomaly.features import TRANSFORMS, load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--out", default="models")
    ap.add_argument("--transform", nargs="*", default=list(TRANSFORMS), choices=list(TRANSFORMS))
    args = ap.parse_args()
    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    for tf in args.transform:
        t0 = time.time()
        det = fit_detector(dev, durations, tf)
        p = save_detector(det, Path(args.out) / f"detector_{tf}.pkl", note=f"features: {args.features}")
        print(f"{tf}: {det.n_beats} development beats -> {p} ({p.stat().st_size / 1e6:.1f} MB, "
              f"{time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
