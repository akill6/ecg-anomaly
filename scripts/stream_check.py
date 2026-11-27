"""Does chunked (memory-safe) processing give the same beats and features as the whole record?

    python scripts/stream_check.py --data-dir data/raw/mitdb --records 100 119 207 --chunk 300

For every record the table of the whole-record pipeline is compared with the chunked one: beats
found, matched beats, how far the features differ (median absolute difference relative to the
feature's own IQR) and the peak Python memory of both.
"""

import argparse
import time
import tracemalloc

import numpy as np
import pandas as pd

from ecg_anomaly.data import load_record
from ecg_anomaly.features.dataset import record_table
from ecg_anomaly.features.normalize import ALL_FEATURES
from ecg_anomaly.stream import process_signal_chunked


def measured(fn):
    tracemalloc.start()
    t0 = time.time()
    out = fn()
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return out, time.time() - t0, peak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/mitdb")
    ap.add_argument("--records", nargs="+", default=["100", "119", "207"])
    ap.add_argument("--chunk", type=float, default=300.0, help="chunk length [s]")
    ap.add_argument("--overlap", type=float, default=60.0, help="context on each side [s]")
    ap.add_argument("--out", default="results/stream_check.csv")
    args = ap.parse_args()

    rows, worst = [], {}
    for name in args.records:
        rec = load_record(name, args.data_dir, target_fs=250.0)
        (whole, _), t_w, m_w = measured(lambda: record_table(rec))
        (chunk, _), t_c, m_c = measured(lambda: process_signal_chunked(
            rec.signal, rec.fs, args.chunk, args.overlap, record=name))
        a, b = whole["sample"].to_numpy(), chunk["sample"].to_numpy()
        j = np.abs(a[:, None] - b[None, :]).argmin(axis=1) if len(a) * len(b) < 4e8 else \
            np.clip(np.searchsorted(b, a), 0, len(b) - 1)
        ok = np.abs(a - b[j]) <= 2
        diffs = {}
        for c in ALL_FEATURES:
            iqr = whole[c].quantile(0.75) - whole[c].quantile(0.25)
            iqr = iqr if iqr > 1e-9 else 1.0
            diffs[c] = float(np.median(np.abs(whole[c].to_numpy()[ok] - chunk[c].to_numpy()[j][ok])) / iqr)
        worst[name] = sorted(diffs.items(), key=lambda kv: -kv[1])[:3]
        rows.append({"record": name, "minutes": len(rec.signal) / rec.fs / 60,
                     "beats_whole": len(a), "beats_chunked": len(b),
                     "matched_pct": 100 * ok.mean(), "median_feature_diff_iqr": float(np.median(list(diffs.values()))),
                     "max_feature_diff_iqr": max(diffs.values()),
                     "peak_MB_whole": m_w, "peak_MB_chunked": m_c, "s_whole": t_w, "s_chunked": t_c})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))
    for k, v in worst.items():
        print(f"{k}: most different features", [(n, round(d, 3)) for n, d in v])


if __name__ == "__main__":
    main()
