"""Beats of people without significant arrhythmias: MIT-BIH Normal Sinus Rhythm Database (PhysioNet).

    python scripts/research/prepare_healthy.py            # downloads ~580 MB once, writes data/processed_nsrdb

18 long recordings (128 Hz, resampled to 250 Hz like everything else). One hour of each is used,
starting two hours in; the first channel is taken. Record 16265 is left out: it is a demo
recording of the app, so the network must not train on it. ODC-By 1.0, see DATA_LICENSES.md.
"""

import argparse

import numpy as np
import pandas as pd

from ecg_anomaly.data import download_database
from ecg_anomaly.deep.context import (
    DEMO_RECORD,
    load_slice,
)
from ecg_anomaly.features.dataset import list_records, record_table, save_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/nsrdb")
    ap.add_argument("--out", default="data/processed_nsrdb")
    ap.add_argument("--start-hour", type=float, default=2.0)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()

    if not a.no_download:
        failed = download_database("nsrdb", a.raw)
        if failed:
            raise SystemExit(f"not downloaded: {', '.join(failed)}. Run the same command again.")
    names = [n for n in list_records(a.raw) if n != DEMO_RECORD]
    if not names:
        raise SystemExit(f"no records in {a.raw}")

    tables, beats, durations = [], [], {}
    for name in names:
        table, waves = record_table(load_slice(name, a.raw, a.start_hour, a.hours))
        table.insert(1, "split", "healthy")
        tables.append(table)
        beats.append(waves.astype(np.float32))
        durations[name] = table.attrs["duration_s"]
        print(f"{name}: {len(table)} beats, {(table.cls == 'N').sum()} normal", flush=True)
    table = pd.concat(tables, ignore_index=True)
    save_dataset(table, np.concatenate(beats), durations, a.out)
    print(f"saved {a.out}: {(table.cls == 'N').sum()} normal beats of {len(names)} people")


if __name__ == "__main__":
    main()
