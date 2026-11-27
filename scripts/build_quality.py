"""Signal quality per beat for an existing feature table.

    python scripts/build_quality.py --features data/processed --data-dir data/raw/mitdb
    python scripts/build_quality.py --features data/processed_svdb --data-dir data/raw/svdb

Reads the records again (same lead and sampling rate as the table) and writes
<features>/quality.csv.gz with record, sample, noise_ratio, p2p_ratio, bad.
"""

import argparse
from pathlib import Path

import pandas as pd

from ecg_anomaly.data import load_record
from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.quality import beat_quality


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--data-dir", default="data/raw/mitdb")
    ap.add_argument("--fs", type=float, default=250.0)
    ap.add_argument("--lead", default=None)
    args = ap.parse_args()
    table, _, _ = load_dataset(args.features)
    out = []
    for name, sub in table.groupby("record", sort=False):
        rec = load_record(name, args.data_dir, target_fs=args.fs, lead=args.lead)
        q = beat_quality(rec.signal, rec.fs, sub["sample"].to_numpy())
        out.append(q.assign(record=name))
        print(f"{name}: noise_ratio median {q.noise_ratio.median():.2f}, "
              f"p90 {q.noise_ratio.quantile(0.9):.2f}, bad {q.bad.mean():.1%}")
    res = pd.concat(out, ignore_index=True)[["record", "sample", "noise_ratio", "p2p_ratio", "bad"]]
    res.to_csv(Path(args.features) / "quality.csv.gz", index=False)
    print(f"\nSaved {len(res)} beats to {args.features}/quality.csv.gz")


if __name__ == "__main__":
    main()
