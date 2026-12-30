"""Step 9: supervised reference (what do labels buy?).

    python scripts/research/phase16_supervised.py --features data/processed --ext data/processed_svdb

Same features, normalisation, records, metrics and threshold rule as the unsupervised detector;
only the classifier is trained with the labels of the development records (DS1). DS2 / SVDB are
used only to evaluate (they were looked at earlier, so this is a comparison, not a selection).
Writes results/supervised_vs_unsupervised.csv. Takes a few minutes.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_anomaly.demo import fit_detector
from ecg_anomaly.demo.core import NORM, WINDOW
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.calibration import oof_scores
from ecg_anomaly.stream.supervised import evaluate_supervised


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, "dct", oof=False)       # only for the feature columns / models
    cols = det.cols

    def matrix(tab):
        tab = tab.reset_index(drop=True)
        return make_variants(tab, [NORM], WINDOW)[NORM][cols].to_numpy()

    Xd = matrix(dev)
    unsup_dev = oof_scores(Xd, dev["record"].to_numpy(), tuple(range(5)), 5, 200)
    raw = {"MIT-BIH DS2": (table[table.split == "test"].reset_index(drop=True), durations)}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        raw["SVDB"] = (ext.reset_index(drop=True), ext_dur)
    sets = {n: (t, matrix(t), d) for n, (t, d) in raw.items()}
    unsup = {n: np.mean([m.score(x) for m in det.models], axis=0) for n, (_, x, _) in sets.items()}
    res = evaluate_supervised(Xd, dev, durations, sets, unsup_dev, unsup)
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    res.to_csv(out / "supervised_vs_unsupervised.csv", index=False)
    pd.set_option("display.width", 220)
    for how in ("matched", "development"):
        show = res[(res.target_per_h == 10) & (res.threshold == how)].drop(columns=["target_per_h"])
        print(f"\nthreshold: {how}")
        print(show.round(3).to_string(index=False))
    print(f"\nSaved to {out}/supervised_vs_unsupervised.csv (also targets 2 and 30)")


if __name__ == "__main__":
    main()
