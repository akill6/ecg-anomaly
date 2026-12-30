"""Metrics of the two detectors of the app, at the app's own threshold. Nothing is trained or tuned.

    python scripts/research/phase29_metrics.py     # needs models/detector_dct.pkl, models/detector_deep.npz
                                          # and data/raw/{mitdb,svdb,ltdb}

Every record goes through the app's analysis (``demo.analyze``) with its default 10 false alarms
per hour; the alarms are compared with the reference annotations. Sensitivity, specificity,
precision, F1, recall of S / V / F beats, episode sensitivity, false episodes per hour, AUROC,
AUPRC, and 95 % intervals from resampling records. Writes results/phase29.txt and phase29.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_anomaly.data import load_record
from ecg_anomaly.data.mitbih import DS2, PACED
from ecg_anomaly.demo import analyze, annotate
from ecg_anomaly.demo.deep import load_deep
from ecg_anomaly.demo.store import load_detector
from ecg_anomaly.features.dataset import list_records
from ecg_anomaly.stream.episodes import episode_metrics

ANOMALY = ("S", "V", "F")
TARGET = 10.0


def beat_metrics(cls, alarm) -> dict:
    m = np.isin(cls, ("N",) + ANOMALY)
    y, a = np.isin(cls[m], ANOMALY), alarm[m]
    tp, fp = int((y & a).sum()), int((~y & a).sum())
    fn, tn = int((y & ~a).sum()), int((~y & ~a).sum())
    ratio = lambda x, n: x / n if n else np.nan  # noqa: E731
    out = {"sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
           "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn)}
    for k in ANOMALY:
        out[f"recall_{k}"] = ratio(int(alarm[cls == k].sum()), int((cls == k).sum()))
    out.update(TP=tp, FP=fp, FN=fn, TN=tn)
    return out


def rank_metrics(cls, score) -> dict:
    m = np.isin(cls, ("N",) + ANOMALY)
    y = np.isin(cls[m], ANOMALY)
    if not y.any() or y.all():
        return {"auroc": np.nan, "auprc": np.nan, "share_anomalous": float(y.mean()) if len(y) else np.nan}
    return {"auroc": roc_auc_score(y, score[m]), "auprc": average_precision_score(y, score[m]),
            "share_anomalous": float(y.mean())}


def run(detectors, folder, names, hours):
    """The app's analysis of every record with every detector."""
    tables = {d: [] for d in detectors}
    thresholds, durations, annotated = {}, {d: {} for d in detectors}, 0
    for name in names:
        rec = load_record(name, folder, target_fs=250.0)
        if hours:
            n = int(hours * 3600 * rec.fs)
            keep = rec.ann_samples < n
            rec.signal = rec.signal[:n]
            rec.ann_samples, rec.ann_symbols = rec.ann_samples[keep], rec.ann_symbols[keep]
        annotated += int(np.isin(rec.ann_classes, ANOMALY).sum())
        for d, det in detectors.items():
            res = annotate(analyze(det, rec.signal, rec.fs, TARGET, record=name), rec)
            tables[d].append(res.table[["record", "time_s", "score", "alarm", "cls", "noisy"]])
            durations[d][name] = res.analysed_s
            thresholds[d] = res.thr
        print(f"    {name}", flush=True)
    return ({d: pd.concat(t, ignore_index=True) for d, t in tables.items()}, thresholds,
            durations, annotated)


def intervals(tables, names, repeats, seed=0):
    """95 % interval of (autoencoder - forest), resampling whole records, the same ones for both."""
    parts = {d: {r: (g.cls.to_numpy(), g.alarm.to_numpy(bool), g.score.to_numpy(float))
                 for r, g in t.groupby("record")} for d, t in tables.items()}
    records = sorted(set(names) & set.intersection(*(set(p) for p in parts.values())))
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in ("sensitivity", "specificity", "precision", "f1", "auroc", "auprc")}
    for _ in range(repeats):
        pick = rng.choice(records, len(records))
        values = {}
        for d, p in parts.items():
            cls, alarm, score = (np.concatenate([p[r][i] for r in pick]) for i in range(3))
            values[d] = {**beat_metrics(cls, alarm), **rank_metrics(cls, score)}
        for k in diffs:
            diffs[k].append(values["autoencoder"][k] - values["forest"][k])
    return {k: tuple(np.nanpercentile(v, [2.5, 97.5])) for k, v in diffs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--models", default="models")
    ap.add_argument("--ltdb-hours", type=float, default=4.0)
    ap.add_argument("--repeats", type=int, default=500)
    a = ap.parse_args()
    raw, models = Path(a.raw), Path(a.models)
    detectors = {"forest": load_detector(models / "detector_dct.pkl"),
                 "autoencoder": load_deep(models / "detector_deep.npz")}

    lines = ["Both detectors as in the app, 10 false alarms per hour (threshold from DS1).",
             "[..] = 95 % interval of the difference autoencoder - forest (records resampled).", ""]
    rows = []
    for title, folder, names, hours in (
            ("DS2", "mitdb", [r for r in DS2 if r not in PACED], None),
            ("SVDB", "svdb", None, None), ("LTDB", "ltdb", None, a.ltdb_hours)):
        if not ((raw / folder).is_dir() and list_records(raw / folder)):
            lines.append(f"{title}: no data/raw/{folder}, skipped\n")
            continue
        names = names or list_records(raw / folder)
        print(title, flush=True)
        tables, thr, durations, annotated = run(detectors, raw / folder, names, hours)
        values = {}
        for d, t in tables.items():
            cls, alarm, score = t.cls.to_numpy(), t.alarm.to_numpy(bool), t.score.to_numpy(float)
            ep = episode_metrics(t, score, thr[d], durations[d])
            values[d] = {**beat_metrics(cls, alarm), **rank_metrics(cls, score),
                         "episode_sensitivity": ep["sens_episode"],
                         "false_episodes_per_hour": ep["false_episodes_per_hour"],
                         "anomalous_beats_detected": int(np.isin(cls, ANOMALY).sum()) / max(annotated, 1)}
            rows.append({"set": title, "detector": d, "records": len(names), **values[d]})
        ci = intervals(tables, names, a.repeats)
        lines.append(f"{title} ({len(names)} records" + (f", first {hours:g} h" if hours else "") + ")"
                     + ("  - few records, the intervals are unreliable" if len(names) < 10 else ""))
        lines.append(f"  {'metric':26s} {'forest':>8s} {'autoenc.':>9s}   difference")
        for k in values["forest"]:
            f, e = values["forest"][k], values["autoencoder"][k]
            if k in ("TP", "FP", "FN", "TN"):
                lines.append(f"  {k:26s} {f:8d} {e:9d}")
                continue
            note = f"   {e - f:+.3f}" + (f"  [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]" if k in ci else "")
            lines.append(f"  {k:26s} {f:8.3f} {e:9.3f}" + note)
        lines.append("")

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/phase29.csv", index=False)
    text = "\n".join(lines)
    Path("results/phase29.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
