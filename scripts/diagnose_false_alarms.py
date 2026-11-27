"""Step 8: where do the false alarms come from (per record)? Analysis only, the model is not changed.

    python scripts/diagnose_false_alarms.py --features data/processed --ext data/processed_svdb

Uses the fixed detector (as in the demo) and the threshold for --target false episodes per hour.
Sets: MIT-BIH DS2 and SVDB (from the feature tables); LTDB too if results/fresh/ltdb/*.pkl exist
(only the columns that do not need features). Writes results/diagnose_false_alarms.csv.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_anomaly.demo import fit_detector, threshold_for
from ecg_anomaly.demo.core import NORM, WINDOW
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.diagnose import diagnose


def scored(det, table):
    tr = make_variants(table.reset_index(drop=True), [NORM], WINDOW)[NORM].reset_index(drop=True)
    X = tr[det.cols].to_numpy()
    out = table.reset_index(drop=True).copy()
    out["score"] = np.mean([m.score(X) for m in det.models], axis=0)
    if "time_s" not in out:
        raise SystemExit("the feature table has no time_s column")
    return out, tr[det.cols]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--ltdb-cache", default="results/fresh/ltdb")
    ap.add_argument("--target", type=float, default=10.0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, "dct")
    thr = threshold_for(det, args.target)
    print(f"threshold {thr:.4f} for {args.target:g} false episodes per hour (development)")

    sets = {"MIT-BIH DS2": (table[table.split == "test"], durations)}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        sets["SVDB"] = (ext, ext_dur)
    rows = []
    for name, (tab, dur) in sets.items():
        s, z = scored(det, tab)
        rows.append(diagnose(s, thr, dur, z=z).assign(dataset=name))
    cache = Path(args.ltdb_cache)
    if cache.exists():
        res = [pickle.loads(f.read_bytes()) for f in sorted(cache.glob("*.pkl"))]
        res = [r for r in res if "table" in r]
        if res:
            tab = pd.concat([r["table"] for r in res], ignore_index=True)
            rows.append(diagnose(tab, thr, {r["name"]: r["duration_s"] for r in res}).assign(dataset="LTDB"))
    out = pd.concat(rows, ignore_index=True)
    Path(args.out_dir).mkdir(exist_ok=True)
    out.to_csv(Path(args.out_dir) / "diagnose_false_alarms.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    for name, d in out.groupby("dataset", sort=False):
        w = d.head(8)[["record", "hours", "false_per_hour", "share_X", "share_isolated",
                       "share_near_anomaly", "top_features"]]
        print(f"\n{name}: the 8 records with most false alarmed beats per hour")
        print(w.round(2).to_string(index=False))
        tot = d.false_beats.sum()
        if tot:
            for k in ("share_X", "share_isolated", "share_near_anomaly"):
                v = (d[k].fillna(0) * d.false_beats).sum() / tot
                print(f"  all records, {k}: {v:.2f}")
    print(f"\nSaved to {args.out_dir}/diagnose_false_alarms.csv")


if __name__ == "__main__":
    main()
