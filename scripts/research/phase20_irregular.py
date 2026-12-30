"""Step 13: is the irregular-rhythm criterion of the verdict trustworthy? AFDB (AF labelled) and NSRDB (healthy).

    python scripts/research/phase20_irregular.py inspect --data-dir data/raw/ltdb --record 14149 --hours 3
    python scripts/download_data.py --db nsrdb --dest data/raw/nsrdb      # once, if not downloaded
    python scripts/research/phase20_irregular.py eval --sets afdb=data/raw/afdb nsrdb=data/raw/nsrdb --hours 6

Nothing is tuned: the rule is the one of the app (RR windows of 30 s, ``mad_rel`` > 0.084, a unit of 10 min
counts as irregular when >= 20 % of it is irregular). A unit is
  * AF       : an annotated AFIB / AFL interval covers >= 30 s of it,
  * normal   : no abnormal annotated rhythm touches it (all of NSRDB, the sinus parts of AFDB),
  * other    : anything else (not used for sensitivity / specificity, only counted).
``inspect`` looks at one record (e.g. LTDB 14149, flagged 100 % irregular but without an annotated abnormal
rhythm): is the RR sequence of the ANNOTATED beats irregular too (a real irregularity that nobody labelled as a
rhythm) or only the detected R peaks (a detector problem)? Per-record results are cached in results/irregular/.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ecg_anomaly.data import load_record
from ecg_anomaly.stream.af import AF_FEATURE, AF_THRESHOLD, merge_windows, rr_windows
from ecg_anomaly.stream.af_report import rpeak_times
from ecg_anomaly.stream.rhythm import NORMAL_RHYTHMS, load_rhythms

OUT = Path("results/irregular")
AF_NOTES = ("(AFIB", "(AFL")
THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)
RULE_SHARE = 0.20


def overlap(iv: pd.DataFrame, t0: float, t1: float) -> float:
    if iv is None or not len(iv):
        return 0.0
    return float((np.minimum(iv.end_s, t1) - np.maximum(iv.start_s, t0)).clip(lower=0).sum())


def irregular_units(windows: pd.DataFrame, rhythms: pd.DataFrame, record: str, dur: float,
                    unit_s: float = 600.0, thr: float = AF_THRESHOLD) -> pd.DataFrame:
    """One row per unit: share of irregular rhythm (as in the app) and the annotated class."""
    ep = merge_windows(windows, windows[AF_FEATURE] > thr) if len(windows) else pd.DataFrame(columns=["start", "end"])
    af_iv = rhythms[rhythms.rhythm.isin(AF_NOTES)]
    ab_iv = rhythms[~rhythms.rhythm.isin(NORMAL_RHYTHMS)]
    rows, t0 = [], 0.0
    while t0 < dur:
        t1 = min(t0 + unit_s, dur)
        if t1 - t0 >= 0.8 * unit_s:
            irr = float((np.minimum(ep.end, t1) - np.maximum(ep.start, t0)).clip(lower=0).sum()) if len(ep) else 0.0
            af_s, ab_s = overlap(af_iv, t0, t1), overlap(ab_iv, t0, t1)
            cls = "AF" if af_s >= 30 else "normal" if ab_s == 0 else "other"
            rows.append({"record": record, "t0": t0, "irreg": irr / (t1 - t0), "af_s": af_s, "cls": cls})
        t0 += unit_s
    return pd.DataFrame(rows)


def windows_for(name: str, data_dir: str, hours: float | None):
    d = OUT / Path(data_dir).name
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}_{hours}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    rec = load_record(name, data_dir, target_fs=250.0)
    sig = rec.signal if hours is None else rec.signal[: int(hours * 3600 * rec.fs)]
    dur = len(sig) / rec.fs
    rh = load_rhythms(name, data_dir)
    w = rr_windows(rpeak_times(sig, rec.fs, name), {name: dur})
    out = (w, rh, dur)
    f.write_bytes(pickle.dumps(out))
    return out


def stage_eval(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    allrows = []
    for spec in a.sets:
        db, path = spec.split("=")
        names = sorted(p.stem for p in Path(path).glob("*.hea"))
        for i, n in enumerate(names, 1):
            try:
                w, rh, dur = windows_for(n, path, a.hours)
            except Exception as e:
                print(f"[{db} {i}/{len(names)}] {n}: skipped ({e})")
                continue
            u = irregular_units(w, rh, n, dur)
            u["db"] = db
            allrows.append(u)
            print(f"[{db} {i}/{len(names)}] {n}: {len(u)} units", flush=True)
    rows = pd.concat(allrows, ignore_index=True)
    rows.to_csv(OUT / "units.csv", index=False)
    print(f"\nRULE of the app: a 10-min unit is irregular when >= {RULE_SHARE:.0%} of it is irregular (mad_rel > {AF_THRESHOLD})")
    for db, g in rows.groupby("db"):
        af, nm = g[g.cls == "AF"], g[g.cls == "normal"]
        line = f"\n{db}: units {len(g)} (AF {len(af)}, normal {len(nm)}, other {int((g.cls == 'other').sum())})"
        if len(af) and len(nm):
            line += f"   AUROC of the irregular share, AF vs normal: {roc_auc_score(g.cls[g.cls != 'other'] == 'AF', g.irreg[g.cls != 'other']):.3f}"
        print(line)
        for t in THRESHOLDS:
            s = f"  share >= {t:.2f}:"
            if len(af):
                s += f" sensitivity {(af.irreg >= t).mean():.2f}"
            if len(nm):
                s += f"  specificity {(nm.irreg < t).mean():.2f}"
            print(s + ("   <- app rule" if abs(t - RULE_SHARE) < 1e-9 else ""))
        nmr = nm.groupby("record").irreg.agg(units="size", flagged=lambda x: int((x >= RULE_SHARE).sum()), mean_share="mean")
        if len(nmr):
            print("  normal units per record, flagged irregular by the app rule (worst first):")
            print(nmr.sort_values("flagged", ascending=False).head(8).round(2).to_string())
    print(f"\nSaved to {OUT}/")


def stage_inspect(a) -> None:
    rec = load_record(a.record, a.data_dir, target_fs=250.0)
    sig = rec.signal[: int(a.hours * 3600 * rec.fs)]
    dur = len(sig) / rec.fs
    rh = load_rhythms(a.record, a.data_dir)
    print(f"record {a.record}: {dur / 3600:.1f} h analysed")
    print("rhythm notes:", rh.groupby("rhythm").apply(lambda g: round((g.end_s - g.start_s).sum() / 60, 1)).to_dict(), "(minutes)")
    cls = pd.Series(rec.ann_symbols).value_counts().to_dict()
    print("annotated beat symbols:", cls)
    t_ann = rec.ann_samples / rec.fs
    t_ann = t_ann[t_ann < dur]
    t_det = rpeak_times(sig, rec.fs, a.record)["time_s"].to_numpy()
    print(f"beats: annotated {len(t_ann)}, detected {len(t_det)} (ratio {len(t_det) / max(len(t_ann), 1):.2f})")
    for label, t in (("annotated beats", t_ann), ("detected R peaks", t_det)):
        w = rr_windows(pd.DataFrame({"record": a.record, "time_s": t}), {a.record: dur})
        sh = float((w[AF_FEATURE] > AF_THRESHOLD).mean())
        print(f"{label}: windows with mad_rel > {AF_THRESHOLD}: {sh:.0%}; median mad_rel {w[AF_FEATURE].median():.3f}; "
              f"median heart rate {w['hr'].median():.0f} bpm")
    rr = np.diff(t_ann)
    print(f"annotated RR: median {np.median(rr):.2f} s, 5-95 % {np.percentile(rr, 5):.2f}-{np.percentile(rr, 95):.2f} s")
    print("\nIf the annotated beats are irregular too, the irregularity is in the recording (unlabelled rhythm, "
          "frequent ectopy or sinus arrhythmia); if only the detected peaks are, it is a peak-detection problem.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["eval", "inspect"])
    ap.add_argument("--sets", nargs="*", default=["afdb=data/raw/afdb", "nsrdb=data/raw/nsrdb"])
    ap.add_argument("--hours", type=float, default=None, help="only the first N hours of every record")
    ap.add_argument("--data-dir", default="data/raw/ltdb")
    ap.add_argument("--record", default="14149")
    a = ap.parse_args()
    stage_eval(a) if a.stage == "eval" else stage_inspect(a)


if __name__ == "__main__":
    main()
