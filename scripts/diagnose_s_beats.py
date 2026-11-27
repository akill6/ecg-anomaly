"""Step 10: why are S (supraventricular) beats found poorly? Analysis on DEVELOPMENT records only.

    python scripts/diagnose_s_beats.py --features data/processed

Per feature: how well does it separate S beats from normal ones (AUROC, direction-free; V beats for
comparison)? Per model (unsupervised and supervised, both out-of-fold by patient): AUROC and the
share of S beats found at 1 % of normal beats alarmed. The supervised numbers are a ceiling for
what these features can do with labels. DS2 / SVDB are not touched.
Writes results/s_beats_features.csv, s_beats_models.csv, s_beats_records.csv.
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
from ecg_anomaly.stream.diagnose import s_beat_report
from ecg_anomaly.stream.supervised import _target, supervised_oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, "dct", oof=False)
    x = make_variants(dev, [NORM], WINDOW)[NORM][det.cols].reset_index(drop=True)
    rec = dev["record"].to_numpy()
    unsup = oof_scores(x.to_numpy(), rec, tuple(range(5)), 5, 200)
    keep = dev["cls"].to_numpy() != "Q"
    y = _target(dev["cls"])
    # all anomalies as the positive class would hide S; here the classifier learns S, V, F together
    # exactly as in the supervised reference of step 9
    sup = supervised_oof(x.to_numpy(), y, rec)
    r = s_beat_report(x[keep], dev["cls"].to_numpy()[keep], rec[keep], unsup[keep], sup[keep])
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    for k in ("features", "models", "records"):
        r[k].to_csv(out / f"s_beats_{k}.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"S beats in the development records: {int((dev.cls == 'S').sum())} "
          f"(N: {int((dev.cls == 'N').sum())}, V: {int((dev.cls == 'V').sum())})")
    print("\nSingle features (S vs N):\n", r["features"].round(3).head(12).to_string(index=False))
    print("\nModels:\n", r["models"].round(3).to_string(index=False))
    print("\nRecords with the most S beats:\n", r["records"].round(2).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
