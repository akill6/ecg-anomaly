"""Step 12: calibrate the verdict rule of the app on annotated data, then check it once on LTDB.

    python scripts/research/phase19_verdict.py dev                      # DS1 (patient-wise out-of-fold) -> rule.json
    python scripts/research/phase19_verdict.py fresh --data-dir data/raw/ltdb      # ONE look at LTDB, rule frozen

Labels are used only to evaluate, never to raise alarms. The unit is 10 min of a recording; the truth of
a unit = a cluster of >= 5 annotated S/V/F beats (gaps < 30 s) or an annotated abnormal rhythm >= 30 s
(see ecg_anomaly/demo/verdict_eval.py). Stage ``dev``: every DS1 record is analysed by a detector that
never saw it (4 folds by record), the grid of rules is searched on these units and the best rule is
written to results/verdict/rule.json. Stage ``fresh`` reads that file and only applies it to LTDB (and,
for comparison, the provisional rule of the app and "always review"). It refuses a second run
unless --again is given: a second look would make the result as honest as a tuned one.
Per-record unit tables are cached in results/verdict/, so an interrupted run continues.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_anomaly.data import load_record
from ecg_anomaly.data.mitbih import DS1, DS2
from ecg_anomaly.demo import analyze, fit_detector, threshold_for
from ecg_anomaly.demo.summary import VerdictRule
from ecg_anomaly.demo.verdict_eval import grid_search, metrics, per_record, predict, unit_rows
from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.rhythm import load_rhythms

OUT = Path("results/verdict")
PROV = VerdictRule()
PROV_ARGS = (PROV.rate_per_hour, PROV.cluster_beats, PROV.irregular_share)


def rows_for(det, thr, name, data_dir, unit_s, hours=None) -> pd.DataFrame:
    rec = load_record(name, data_dir, target_fs=250.0)
    sig = rec.signal if hours is None else rec.signal[: int(hours * 3600 * rec.fs)]
    res = analyze(det, sig, rec.fs, thr=thr, record=name)
    try:
        rh = load_rhythms(name, data_dir)
    except Exception:
        rh = None
    return unit_rows(res, rec.ann_samples / rec.fs, rec.ann_classes, rh, name, unit_s)


def fit(dev, durations, records=None):
    sub = dev if records is None else dev[dev.record.isin(records)]
    det = fit_detector(sub.reset_index(drop=True), {r: durations[r] for r in sub.record.unique()}, "dct")
    return det, threshold_for(det, 10.0)


def show(title: str, m: dict) -> None:
    print(f"{title:<26} units {m['units']:>5} (pos {m['positive']}, neg {m['negative']})  sens {m['sens']:.2f}  "
          f"spec {m['spec']:.2f}  ppv {m['ppv']:.2f}  review {m['review_share']:.0%}  | by type: "
          f"V/F {m['sens_vf']:.2f}  S {m['sens_s']:.2f}  rhythm {m['sens_rhythm']:.2f}")


def stage_dev(a) -> None:
    d = OUT / "dev"
    d.mkdir(parents=True, exist_ok=True)
    table, _, durations = load_dataset(a.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    recs = [r for r in DS1 if r in set(dev.record)]
    folds = [recs[i::4] for i in range(4)]
    for k, fold in enumerate(folds, 1):
        todo = [r for r in fold if not (d / f"{r}.csv").exists()]
        if not todo:
            continue
        t0 = time.time()
        det, thr = fit(dev, durations, [r for r in recs if r not in fold])
        print(f"fold {k}/4: fitted without {fold}, threshold {thr:.3f} ({time.time() - t0:.0f} s)", flush=True)
        for r in todo:
            unit_rows_df = rows_for(det, thr, r, a.mitdb, a.unit)
            unit_rows_df.to_csv(d / f"{r}.csv", index=False)
            print(f"  {r}: {len(unit_rows_df)} units", flush=True)
    if a.use_ds2:
        todo = [r for r in DS2 if not (d / f"{r}.csv").exists()]
        if todo:
            det, thr = fit(dev, durations)
            for r in todo:
                rows_for(det, thr, r, a.mitdb, a.unit).to_csv(d / f"{r}.csv", index=False)
                print(f"  {r} (detector fitted on DS1): done", flush=True)
    names = recs + (DS2 if a.use_ds2 else [])
    rows = pd.concat([pd.read_csv(d / f"{r}.csv", dtype={"record": str}) for r in names if (d / f"{r}.csv").exists()],
                     ignore_index=True)
    rows.to_csv(OUT / "dev_units.csv", index=False)
    g = grid_search(rows)
    g.to_csv(OUT / "dev_grid.csv", index=False)
    best = g.iloc[0]
    rule = {"rate_per_hour": float(best.rate), "cluster_beats": int(best.cluster), "irregular_share": float(best.irreg),
            "unit_s": a.unit, "dev_units": len(rows), "dev_records": len(rows.record.unique()), "note": "DS1 OOF" + (" + DS2" if a.use_ds2 else "")}
    (OUT / "rule.json").write_text(json.dumps(rule, indent=1))
    print(f"\nDEVELOPMENT ({len(rows)} units, {rows.record.nunique()} records, truth positive {rows.truth.mean():.0%})")
    show("provisional rule", metrics(rows, predict(rows, *PROV_ARGS)))
    show("always review", metrics(rows, np.ones(len(rows), bool)))
    for i in range(5):
        r = g.iloc[i]
        show(f"grid #{i + 1} R{r.rate:g} C{int(r.cluster)} I{r.irreg:g}", metrics(rows, predict(rows, r.rate, int(r.cluster), r.irreg)))
    print(f"\nFROZEN RULE (best by balanced accuracy): {rule}")
    print("These numbers are optimistic (the rule was chosen on these units). Now run the 'fresh' stage ONCE.")


def stage_fresh(a) -> None:
    final = OUT / f"{a.name}_summary.csv"
    if final.exists() and not a.again:
        raise SystemExit(f"{a.name} was already evaluated. --again makes the result less honest.")
    rule = json.loads((OUT / "rule.json").read_text())
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    names = a.records or sorted(p.stem for p in Path(a.data_dir).glob("*.hea"))
    det = thr = None
    parts = []
    for i, r in enumerate(names, 1):
        f = d / f"{r}.csv"
        if not f.exists():
            if det is None:
                table, _, durations = load_dataset(a.features)
                dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
                det, thr = fit(dev, durations)
            t0 = time.time()
            try:
                rows_for(det, thr, r, a.data_dir, rule["unit_s"], a.hours).to_csv(f, index=False)
            except Exception as e:
                print(f"[{i}/{len(names)}] {r}: skipped ({e})")
                continue
            print(f"[{i}/{len(names)}] {r}: {time.time() - t0:.0f} s", flush=True)
        parts.append(pd.read_csv(f, dtype={"record": str}))
    rows = pd.concat(parts, ignore_index=True)
    rows.to_csv(OUT / f"{a.name}_units.csv", index=False)
    cal = (rule["rate_per_hour"], rule["cluster_beats"], rule["irregular_share"])
    res = {"calibrated (frozen)": predict(rows, *cal), "provisional": predict(rows, *PROV_ARGS),
           "always review": np.ones(len(rows), bool)}
    print(f"\n{a.name.upper()} ({len(rows)} units, {rows.record.nunique()} records, truth positive {rows.truth.mean():.0%})")
    summ = []
    for k, p in res.items():
        m = metrics(rows, p)
        show(k, m)
        summ.append({"rule": k, **m})
    pd.DataFrame(summ).to_csv(final, index=False)
    pr = per_record(rows, res["calibrated (frozen)"])
    pr.to_csv(OUT / f"{a.name}_records.csv", index=False)
    print("\nper record (calibrated rule):")
    print(pr.round(2).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dev", "fresh"])
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--mitdb", default="data/raw/mitdb")
    ap.add_argument("--data-dir", default="data/raw/ltdb")
    ap.add_argument("--name", default="ltdb")
    ap.add_argument("--unit", type=float, default=600.0, help="unit length, s")
    ap.add_argument("--use-ds2", action="store_true", help="add DS2 (detector fitted on DS1) to the development units")
    ap.add_argument("--hours", type=float, default=None, help="only the first N hours of each fresh record")
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--again", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stage_dev(a) if a.stage == "dev" else stage_fresh(a)


if __name__ == "__main__":
    main()
