"""Step 7: one-shot check on databases never used in the project.

    python scripts/download_data.py --db ltdb --dest data/raw/ltdb
    python scripts/download_data.py --db afdb --dest data/raw/afdb --records 04015 04043 04048 04126 04746 04908 04936 05091 05121 05261 06426 06453 06995 07162 07859 07879 07910 08215 08219 08378 08405 08434 08455
    python scripts/research/phase15_fresh.py --name ltdb --data-dir data/raw/ltdb
    python scripts/research/phase15_fresh.py --name afdb --data-dir data/raw/afdb --no-beats

The detector (hand features, DCT, causal per-patient normalisation, ensemble of 5 forests), the
alarm threshold (10 false episodes per hour, out-of-fold on the development records) and the AF
threshold (mad_rel > 0.084) are FIXED; nothing is tuned here. Run it once per database: the
summary is not overwritten unless --again is given (looking again and changing things would make
the result no better than DS2). Per-record results are cached in results/fresh/<name>/, so an
interrupted run continues. --hours limits every record to its first N hours (faster).

LTDB: beat labels -> episode sensitivity and false alarms; its rhythm labels also give an AF check.
AFDB: only rhythm labels (use --no-beats) -> AF / irregular rhythm check.
Writes results/fresh/<name>_beats_records.csv, _beats_pooled.csv, _af_records.csv, _af_pooled.csv.
"""

import argparse
import pickle
import time
from pathlib import Path

import pandas as pd

from ecg_anomaly.data import load_record
from ecg_anomaly.demo import fit_detector, threshold_for
from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.af import AF_FEATURE, AF_THRESHOLD
from ecg_anomaly.stream.fresh import pool_af, pool_beats, process_record
from ecg_anomaly.stream.rhythm import load_rhythms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label of the database, e.g. ltdb")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--features", default="data/processed", help="development feature table")
    ap.add_argument("--target", type=float, default=10.0, help="false alarm episodes per hour")
    ap.add_argument("--no-beats", action="store_true", help="no usable beat annotations")
    ap.add_argument("--hours", type=float, default=None, help="only the first N hours of a record")
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--again", action="store_true", help="overwrite an existing summary")
    ap.add_argument("--out-dir", default="results/fresh")
    args = ap.parse_args()

    out = Path(args.out_dir)
    cache = out / args.name
    cache.mkdir(parents=True, exist_ok=True)
    final = out / f"{args.name}_af_pooled.csv"
    beats_final = out / f"{args.name}_beats_pooled.csv"
    if (final.exists() or beats_final.exists()) and not args.again:
        raise SystemExit(f"{args.name} was already evaluated ({out}). Use --again only if you "
                         "understand that a second look makes the result less honest.")

    names = args.records or sorted(p.stem for p in Path(args.data_dir).glob("*.hea"))
    print(f"{args.name}: {len(names)} records; fitting the fixed detector on the development records")
    table, _, durations = load_dataset(args.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, "dct")
    thr = threshold_for(det, args.target)
    print(f"alarm threshold {thr:.4f} ({args.target:g} false episodes per hour on development), "
          f"AF rule {AF_FEATURE} > {AF_THRESHOLD}")

    results = []
    for i, name in enumerate(names, 1):
        f = cache / f"{name}.pkl"
        if f.exists():
            results.append(pickle.loads(f.read_bytes()))
            print(f"[{i}/{len(names)}] {name}: cached")
            continue
        t0 = time.time()
        try:
            rec = load_record(name, args.data_dir, target_fs=250.0)
            rh = load_rhythms(name, args.data_dir)
        except Exception as e:
            print(f"[{i}/{len(names)}] {name}: skipped ({e})")
            continue
        sig = rec.signal if args.hours is None else rec.signal[: int(args.hours * 3600 * rec.fs)]
        beats = None if args.no_beats else {"ann_samples": rec.ann_samples,
                                            "ann_symbols": rec.ann_symbols}
        r = process_record(det, sig, rec.fs, name, thr, beats, rh)
        f.write_bytes(pickle.dumps(r))
        results.append(r)
        print(f"[{i}/{len(names)}] {name}: {len(sig) / rec.fs / 3600:.1f} h, {r['n_beats']} beats, "
              f"{time.time() - t0:.0f} s")

    per, pooled = pool_beats(results, thr)
    if len(per):
        per.to_csv(out / f"{args.name}_beats_records.csv", index=False)
        pd.DataFrame([pooled]).to_csv(beats_final, index=False)
        keys = [k for k in ("episodes", "detected", "sens_episode", "sens_episode_V",
                            "sens_episode_S", "false_episodes_per_hour") if k in pooled]
        print("\nBEATS / EPISODES (pooled):", {k: round(float(pooled[k]), 3) for k in keys})
    per_af, pooled_af = pool_af(results)
    if len(per_af):
        per_af.to_csv(out / f"{args.name}_af_records.csv", index=False)
        pd.DataFrame([pooled_af]).to_csv(final, index=False)
        cols = ["af_windows", "normal_windows", "auroc", "auprc", "window_sens", "af_intervals",
                "af_intervals_detected", "false_per_hour", "other_rhythm_per_hour"]
        print("\nAF / IRREGULAR RHYTHM (pooled):", {k: round(float(pooled_af[k]), 3) for k in cols})
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
