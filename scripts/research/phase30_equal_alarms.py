"""Forest, autoencoder and their combination at the SAME number of false alarms. App unchanged.

    python scripts/research/phase30_equal_alarms.py    # needs models/detector_dct.pkl, detector_deep.npz,
                                              # data/processed and data/raw/{mitdb,svdb,ltdb}

The combination is (1 - w) * forest + w * autoencoder, both scores put on a common scale with the
median and spread of DS1. ``w`` is chosen on DS1 only (AUPRC; the forest scores DS1 patients it was
not fitted on). For the comparison the threshold of every method is set on each test set so that it
gives the same number of false episodes per hour: this compares the methods, it is NOT how a
threshold would be chosen in use. Writes results/phase30.txt and phase30.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from phase29_metrics import beat_metrics, rank_metrics, run

from ecg_anomaly.data.mitbih import DS1, DS2, PACED
from ecg_anomaly.demo import fit_detector
from ecg_anomaly.demo.deep import load_deep
from ecg_anomaly.demo.store import load_detector
from ecg_anomaly.features import load_dataset
from ecg_anomaly.features.dataset import list_records
from ecg_anomaly.stream.episodes import (
    episode_metrics,
    episode_sweep,
    threshold_for_episode_rate,
    threshold_grid,
)

METHODS = ("forest", "autoencoder", "combined")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
RATES = (5.0, 10.0, 20.0)
SHOWN = ("sensitivity", "precision", "f1", "recall_S", "recall_V", "recall_F")


def both_scores(forest, deep, folder, names, hours=None):
    """One row per beat with both scores (the two analyses find the same beats)."""
    tables, _, durations, _ = run({"forest": forest, "autoencoder": deep}, folder, names, hours)
    f, a = tables["forest"], tables["autoencoder"]
    assert len(f) == len(a) and np.allclose(f.time_s, a.time_s) and (f.record == a.record).all()
    out = f[["record", "time_s", "cls"]].copy()
    out["forest"], out["autoencoder"] = f.score.to_numpy(), a.score.to_numpy()
    return out, durations["forest"]


def combine(table, scale, w):
    z = {m: (table[m].to_numpy() - scale[m][0]) / scale[m][1] for m in ("forest", "autoencoder")}
    return (1 - w) * z["forest"] + w * z["autoencoder"]


def at_rate(table, durations, method, rate):
    score, cls = table[method].to_numpy(), table.cls.to_numpy()
    grid = np.r_[score.max(), threshold_grid(table, score, 300)]     # the first: no alarm at all
    sweep = episode_sweep(table, score, durations, grid)
    thr = float(threshold_for_episode_rate(sweep, rate).thr)
    ep = episode_metrics(table, score, thr, durations)
    alarm = score > thr
    return {**beat_metrics(cls, alarm), "episode_sensitivity": ep["sens_episode"],
            "false_episodes_per_hour": ep["false_episodes_per_hour"]}, alarm


def interval(table, alarms, a, b, repeats, seed=0):
    """95 % interval of sensitivity(a) - sensitivity(b), resampling records."""
    cls, rec = table.cls.to_numpy(), table.record.to_numpy()
    anomalous = np.isin(cls, ("S", "V", "F"))
    names = sorted(set(rec))
    hits = np.array([[alarms[m][(rec == r) & anomalous].sum() for m in (a, b)] for r in names])
    total = np.array([((rec == r) & anomalous).sum() for r in names])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(names), (repeats, len(names)))
    n = np.maximum(total[pick].sum(1), 1)
    return np.percentile((hits[pick, 0].sum(1) - hits[pick, 1].sum(1)) / n, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--models", default="models")
    ap.add_argument("--ltdb-hours", type=float, default=4.0)
    ap.add_argument("--repeats", type=int, default=2000)
    a = ap.parse_args()
    raw, models = Path(a.raw), Path(a.models)
    forest = load_detector(models / "detector_dct.pkl")
    deep = load_deep(models / "detector_deep.npz")

    print("DS1 (the forest is refitted without the patients it scores)", flush=True)
    table, _, durations = load_dataset(a.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    names = [r for r in DS1 if r not in PACED]
    folds = np.array_split(np.random.default_rng(0).permutation(names), 4)
    parts, ds1_durations = [], {}
    for held in folds:
        det = fit_detector(dev[~dev.record.isin(held)], durations, "dct", oof=False)
        t, d = both_scores(det, deep, raw / "mitdb", list(held))
        parts.append(t)
        ds1_durations.update(d)
    ds1 = pd.concat(parts, ignore_index=True)
    scale = {m: (ds1[m].median(), ds1[m].quantile(0.75) - ds1[m].quantile(0.25))
             for m in ("forest", "autoencoder")}
    cv = {w: rank_metrics(ds1.cls.to_numpy(), combine(ds1, scale, w))["auprc"] for w in WEIGHTS}
    w = max(cv, key=cv.get)
    lines = ["DS1 AUPRC by weight of the autoencoder: "
             + ", ".join(f"{k:g}: {v:.3f}" for k, v in cv.items()) + f"  -> chosen {w:g}", ""]

    rows = []
    for title, folder, records, hours in (
            ("DS2", "mitdb", [r for r in DS2 if r not in PACED], None),
            ("SVDB", "svdb", None, None), ("LTDB", "ltdb", None, a.ltdb_hours)):
        if not ((raw / folder).is_dir() and list_records(raw / folder)):
            lines.append(f"{title}: no data/raw/{folder}, skipped\n")
            continue
        print(title, flush=True)
        t, dur = both_scores(forest, deep, raw / folder, records or list_records(raw / folder), hours)
        t["combined"] = combine(t, scale, w)
        rank = {m: rank_metrics(t.cls.to_numpy(), t[m].to_numpy()) for m in METHODS}
        lines.append(f"{title} ({t.record.nunique()} records)" + " " * 14
                     + "".join(f"{m:>13s}" for m in METHODS))
        for k in ("auroc", "auprc"):
            lines.append(f"  {k:30s}" + "".join(f"{rank[m][k]:13.3f}" for m in METHODS))
        for rate in RATES:
            got = {m: at_rate(t, dur, m, rate) for m in METHODS}
            lines.append(f"  -- at most {rate:g} false episodes per hour --")
            for k in SHOWN + ("episode_sensitivity", "false_episodes_per_hour"):
                lines.append(f"  {k:30s}" + "".join(f"{got[m][0][k]:13.3f}" for m in METHODS))
            alarms = {m: got[m][1] for m in METHODS}
            for m in ("autoencoder", "combined"):
                lo, hi = interval(t, alarms, m, "forest", a.repeats)
                lines.append(f"  sensitivity {m} - forest, 95 %: [{lo:+.3f}, {hi:+.3f}]")
            rows += [{"set": title, "rate": rate, "method": m, **rank[m], **got[m][0]} for m in METHODS]
        lines.append("")

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/phase30.csv", index=False)
    text = "\n".join(lines)
    Path("results/phase30.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
