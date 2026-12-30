"""Frozen models, nothing trained or tuned: results record by record, and one final check on the European ST-T Database.

    python scripts/research/phase33_final.py             # DS2, SVDB, LTDB (already seen before)
    python scripts/research/phase33_final.py --final     # once

European ST-T Database (PhysioNet "edb", CNR Pisa / European Society of Cardiology, 90 records of
2 h) was never used for any choice:
    python scripts/download_data.py --db edb --dest data/raw/edb

FIXED BEFORE IT WAS OPENED: lead MLIII where the record has it, else its first lead; the main result is both detectors at the app's own threshold
(10 false alarms per hour, taken from DS1). Sensitivity at equal false-episode rates of 5, 10 and
20 per hour, AUROC and AUPRC are reported next to it. Nothing is changed after this run.
Writes results/phase33[_edb].txt and ..._records.csv (one line per record and detector).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from phase29_metrics import ANOMALY, TARGET, beat_metrics, rank_metrics
from phase30_equal_alarms import interval
from phase31_premature import at_rate

from ecg_anomaly.data import load_record
from ecg_anomaly.data.mitbih import DS2, PACED
from ecg_anomaly.demo import analyze, annotate
from ecg_anomaly.demo.deep import load_deep
from ecg_anomaly.demo.store import load_detector
from ecg_anomaly.features.dataset import list_records
from ecg_anomaly.stream.episodes import episode_metrics

SHOWN = ("sensitivity", "specificity", "precision", "f1", "recall_S", "recall_V", "recall_F",
         "episode_sensitivity", "false_episodes_per_hour", "auroc", "auprc")


def run_set(detectors, folder, names, hours, lead):
    tables = {d: [] for d in detectors}
    thr, durations = {}, {d: {} for d in detectors}
    for name in names:
        rec = load_record(name, folder, target_fs=250.0, lead=lead)
        if lead and rec.lead != lead:  # the fixed rule: MLIII, else the record's first lead
            import wfdb

            rec = load_record(name, folder, target_fs=250.0,
                              lead=wfdb.rdheader(str(folder / name)).sig_name[0])
        if hours:
            n = int(hours * 3600 * rec.fs)
            keep = rec.ann_samples < n
            rec.signal = rec.signal[:n]
            rec.ann_samples, rec.ann_symbols = rec.ann_samples[keep], rec.ann_symbols[keep]
        for d, det in detectors.items():
            res = annotate(analyze(det, rec.signal, rec.fs, TARGET, record=name), rec)
            tables[d].append(res.table[["record", "time_s", "score", "alarm", "cls", "noisy"]])
            durations[d][name] = res.analysed_s
            thr[d] = res.thr
        print(f"    {name} (lead {rec.lead})", flush=True)
    return {d: pd.concat(t, ignore_index=True) for d, t in tables.items()}, thr, durations


def per_record(title, tables, thr, durations):
    rows = []
    for d, t in tables.items():
        for r, g in t.groupby("record", sort=True):
            m = beat_metrics(g.cls.to_numpy(), g.alarm.to_numpy(bool))
            ep = episode_metrics(g, g.score.to_numpy(float), thr[d], {r: durations[d][r]})
            rows.append({"set": title, "record": r, "detector": d,
                         "anomalous_beats": int(np.isin(g.cls, ANOMALY).sum()),
                         "sensitivity": m["sensitivity"], "precision": m["precision"],
                         "false_episodes_per_hour": ep["false_episodes_per_hour"],
                         "hours": durations[d][r] / 3600})
    return rows


def report(title, tables, thr, durations):
    names = list(tables)
    values = {}
    for d, t in tables.items():
        score = t.score.to_numpy(float)
        ep = episode_metrics(t, score, thr[d], durations[d])
        values[d] = {**beat_metrics(t.cls.to_numpy(), t.alarm.to_numpy(bool)),
                     **rank_metrics(t.cls.to_numpy(), score),
                     "episode_sensitivity": ep["sens_episode"],
                     "false_episodes_per_hour": ep["false_episodes_per_hour"]}
    lines = [f"{title} ({next(iter(tables.values())).record.nunique()} records)",
             "  at the app's threshold" + "".join(f"{d:>14s}" for d in names)]
    lines += [f"  {k:22s}" + "".join(f"{values[d][k]:14.3f}" for d in names) for k in SHOWN]

    both = tables[names[0]][["record", "time_s", "cls"]].copy()
    for d in names:
        assert len(tables[d]) == len(both)
        both[d] = tables[d].score.to_numpy(float)
    lines.append("  sensitivity at equal false episodes per hour:")
    for rate in (5, 10, 20):
        got = {d: at_rate(both, durations[d], d, rate) for d in names}
        lo, hi = interval(both, {d: got[d][1] for d in names}, "autoencoder", "forest", 2000)
        lines.append(f"  {f'at most {rate}/h':22s}"
                     + "".join(f"{got[d][0]['sensitivity']:14.3f}" for d in names)
                     + f"   autoencoder - forest 95 % [{lo:+.3f}, {hi:+.3f}]")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--models", default="models")
    ap.add_argument("--ltdb-hours", type=float, default=4.0)
    a = ap.parse_args()
    raw, models = Path(a.raw), Path(a.models)
    out = Path("results/phase33_edb.txt" if a.final else "results/phase33.txt")
    if a.final and out.exists():
        sys.exit(f"{out} already exists: the final check is run once. Send that file.")
    sets = ([("European ST-T", "edb", None, None, "MLIII")] if a.final else
            [("DS2", "mitdb", [r for r in DS2 if r not in PACED], None, None),
             ("SVDB", "svdb", None, None, None), ("LTDB", "ltdb", None, a.ltdb_hours, None)])
    for _, folder, *_ in sets:
        if not ((raw / folder).is_dir() and list_records(raw / folder)):
            sys.exit(f"no data in {raw / folder}")
    if a.final and len(list_records(raw / "edb")) != 90:
        print(f"WARNING: {len(list_records(raw / 'edb'))} of 90 records. "
              "Stop (Ctrl+C) and finish the download first.")
        if input("Continue anyway? [y/N] ").lower() != "y":
            return
    detectors = {"forest": load_detector(models / "detector_dct.pkl"),
                 "autoencoder": load_deep(models / "detector_deep.npz")}

    texts, rows = [], []
    for title, folder, names, hours, lead in sets:
        print(title, flush=True)
        tables, thr, durations = run_set(detectors, raw / folder,
                                         names or list_records(raw / folder), hours, lead)
        texts.append(report(title, tables, thr, durations))
        rows += per_record(title, tables, thr, durations)

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out.with_name(out.stem + "_records.csv"), index=False)
    out.write_text("\n".join(texts))
    print("\n" + "\n".join(texts))


if __name__ == "__main__":
    main()
