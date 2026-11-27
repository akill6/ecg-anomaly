"""Step 8c: how many alarm episodes lie in noisy stretches (flag only, nothing is removed).

    python scripts/noisy_alarm_report.py --features data/processed --ext data/processed_svdb

Needs <features>/quality.csv.gz (scripts/build_quality.py) for DS2 / SVDB; LTDB (results/fresh/ltdb
cache + data/raw/ltdb) is recomputed from the records. Writes results/noisy_alarms.csv.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_anomaly.data import load_record
from ecg_anomaly.demo import fit_detector, threshold_for
from ecg_anomaly.demo.core import NOISY_RATIO, NORM, WINDOW
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.diagnose import noisy_report
from ecg_anomaly.stream.gating import attach_quality
from ecg_anomaly.stream.quality import beat_quality


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--ltdb-cache", default="results/fresh/ltdb")
    ap.add_argument("--ltdb-dir", default="data/raw/ltdb")
    ap.add_argument("--target", type=float, default=10.0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, "dct")
    thr = threshold_for(det, args.target)

    def from_features(path, tab):
        q = pd.read_csv(Path(path) / "quality.csv.gz", dtype={"record": str})
        tab = attach_quality(tab.reset_index(drop=True), q)
        tr = make_variants(tab, [NORM], WINDOW)[NORM]
        tab["score"] = np.mean([m.score(tr[det.cols].to_numpy()) for m in det.models], axis=0)
        tab["noisy"] = (tab.noise_ratio > NOISY_RATIO) | tab.bad
        return tab

    rows = {"MIT-BIH DS2": noisy_report(from_features(args.features, table[table.split == "test"]),
                                         thr, durations)}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        rows["SVDB"] = noisy_report(from_features(args.ext, ext), thr, ext_dur)
    cache = Path(args.ltdb_cache)
    if cache.exists():
        res = [r for r in (pickle.loads(f.read_bytes()) for f in sorted(cache.glob("*.pkl")))
               if "table" in r]
        tabs = []
        for r in res:
            rec = load_record(r["name"], args.ltdb_dir, target_fs=250.0)
            tab = r["table"].copy()
            q = beat_quality(rec.signal, rec.fs, np.round(tab.time_s.to_numpy() * rec.fs).astype(int))
            tab["noisy"] = ((q.noise_ratio > NOISY_RATIO) | q.bad).to_numpy()
            tabs.append(tab)
        if tabs:
            rows["LTDB"] = noisy_report(pd.concat(tabs, ignore_index=True), thr,
                                        {r["name"]: r["duration_s"] for r in res})
    out = pd.DataFrame(rows).T
    out["false_noisy_share"] = out.false_noisy / out.false_episodes
    out["true_noisy_share"] = out.true_noisy / out.true_episodes
    Path(args.out_dir).mkdir(exist_ok=True)
    out.to_csv(Path(args.out_dir) / "noisy_alarms.csv")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
