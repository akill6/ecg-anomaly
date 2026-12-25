"""Cut the demo recordings that ship with the app (folder demo_data/).

    python scripts/make_demo_data.py

Takes 30-minute excerpts of public PhysioNet recordings (resampled to 250 Hz) and writes
demo_data/<id>.npy plus demo_data/index.json, which the app reads. Needs the databases that are already
in data/raw (mitdb, afdb, nsrdb). A record that is missing is skipped. The recordings are open data
(PhysioNet, Open Data Commons Attribution License): keep the source line in the index.
"""

import json
from pathlib import Path

import numpy as np

from ecg_anomaly.data import load_record

OUT = Path("demo_data")
MIN = 30
# (id, folder, record, start in minutes, title, what to expect, source)
DEMOS = [
    ("mitdb_100", "data/raw/mitdb", "100", 0, "MIT-BIH 100", "mostly regular rhythm, a few isolated ectopic beats",
     "MIT-BIH Arrhythmia Database, record 100"),
    ("mitdb_119", "data/raw/mitdb", "119", 0, "MIT-BIH 119", "frequent ventricular ectopic beats",
     "MIT-BIH Arrhythmia Database, record 119"),
    ("mitdb_207", "data/raw/mitdb", "207", 0, "MIT-BIH 207", "several kinds of arrhythmia and some noise",
     "MIT-BIH Arrhythmia Database, record 207"),
    ("afdb_04015", "data/raw/afdb", "04015", 60, "AFDB 04015", "stretches of atrial fibrillation",
     "MIT-BIH Atrial Fibrillation Database, record 04015"),
    ("nsrdb_16265", "data/raw/nsrdb", "16265", 120, "NSRDB 16265", "a healthy subject, sinus rhythm",
     "MIT-BIH Normal Sinus Rhythm Database, record 16265"),
]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    index = []
    for did, folder, rec, start_min, title, note, source in DEMOS:
        try:
            r = load_record(rec, folder, target_fs=250.0)
        except Exception as e:
            print(f"{did}: skipped ({e})")
            continue
        a = int(start_min * 60 * r.fs)
        x = r.signal[a: a + int(MIN * 60 * r.fs)].astype("float32")
        if len(x) < 250 * 600:
            print(f"{did}: skipped (the record is too short after minute {start_min})")
            continue
        np.save(OUT / f"{did}.npy", x)
        index.append({"id": did, "file": f"{did}.npy", "fs": 250.0, "title": title,
                      "note": f"{note} (minutes {start_min}-{start_min + len(x) / r.fs / 60:.0f})", "source": source})
        print(f"{did}: {len(x) / r.fs / 60:.0f} min, {x.nbytes / 1e6:.1f} MB")
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    print(f"\n{len(index)} demo recordings in {OUT}/ ({sum(f.stat().st_size for f in OUT.iterdir()) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
