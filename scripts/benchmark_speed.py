"""How long does the whole pipeline take, and how does the time grow with the recording length?

    python scripts/benchmark_speed.py --minutes 1 2 4 8 16 32

Synthetic ECG of the given lengths (250 Hz) goes through the demo pipeline (filter, R peaks, beat
features, normalisation, ensemble of 5 forests, quality, alarm episodes, AF windows) with 10-minute
chunks. The time of every stage is measured; a power law time = a * minutes^b is fitted by least
squares in log-log scale (b = 1 means linear, b = 1.1 would be n log n for these lengths, b = 2
quadratic). The detector is fitted once (not counted) on synthetic features of the same kind.
Writes results/benchmark_speed.csv and benchmark_speed.png.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg_anomaly.demo import fit_detector
from ecg_anomaly.demo.core import WINDOW
from ecg_anomaly.features.normalize import ABSOLUTE_COLS, per_record_normalize
from ecg_anomaly.stream.af import rr_windows
from ecg_anomaly.stream.chunked import process_signal_chunked
from ecg_anomaly.stream.episodes import alarm_episodes
from ecg_anomaly.stream.quality import beat_quality

FS = 250.0


def synthetic_ecg(seconds: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = np.zeros(n)
    t = np.arange(n) / FS
    beats, cur = [], 0.6
    while cur < seconds - 0.6:
        beats.append(cur)
        cur += 0.8 + 0.05 * np.sin(cur / 7) + rng.normal(0, 0.01)
    for bt in beats:
        lo, hi = int(max(0, (bt - 0.6) * FS)), int(min(n, (bt + 0.6) * FS))
        tt = t[lo:hi]
        x[lo:hi] += np.exp(-((tt - bt) ** 2) / (2 * 0.012 ** 2))
        x[lo:hi] += 0.25 * np.exp(-((tt - bt - 0.25) ** 2) / (2 * 0.04 ** 2))
        x[lo:hi] += 0.12 * np.exp(-((tt - bt + 0.18) ** 2) / (2 * 0.02 ** 2))
    return x + rng.normal(0, 0.02, n)


def timed(f):
    t0 = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    # detector: fitted once on the first minutes of the same kind of signal (not part of the timing)
    train, _ = process_signal_chunked(synthetic_ecg(600, seed=1), FS, record="train", keep_beats=False)
    train["split"], train["cls"] = "train", "N"
    train["cls"] = np.where(np.arange(len(train)) % 40 == 0, "V", "N")
    det = fit_detector(train, {"train": 600.0}, "dct")
    rows = []
    for m in args.minutes:
        x = synthetic_ecg(m * 60, seed=2)
        tab, t_feat = timed(lambda: process_signal_chunked(x, FS, record="r", keep_beats=False)[0])
        normed, t_norm = timed(lambda: per_record_normalize(tab, ABSOLUTE_COLS, window=WINDOW))
        score, t_score = timed(lambda: np.mean([mod.score(normed[det.cols].to_numpy())
                                                for mod in det.models], axis=0))
        _, t_qual = timed(lambda: beat_quality(x, FS, tab["sample"].to_numpy()))
        _, t_ep = timed(lambda: alarm_episodes(tab["time_s"], pd.Series(score > np.quantile(score, 0.99)), 3.0))
        _, t_af = timed(lambda: rr_windows(tab[["record", "time_s"]], {"r": m * 60.0}))
        tot = t_feat + t_norm + t_score + t_qual + t_ep + t_af
        rows.append({"minutes": m, "beats": len(tab), "beat_features_s": t_feat, "normalise_s": t_norm,
                     "forest_scoring_s": t_score, "quality_s": t_qual, "episodes_s": t_ep,
                     "af_windows_s": t_af, "total_s": tot, "realtime_factor": m * 60.0 / tot})
        print(f"{m:g} min: {tot:.1f} s total ({m * 60 / tot:.0f}x faster than real time)", flush=True)
    res = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    res.to_csv(out / "benchmark_speed.csv", index=False)

    def exponent(col):
        return np.polyfit(np.log(res.minutes), np.log(res[col].clip(lower=1e-6)), 1)[0] if len(res) > 1 else np.nan

    print("\nfitted exponent b in time ~ minutes^b (1 = linear):")
    for c in ["beat_features_s", "normalise_s", "forest_scoring_s", "quality_s", "episodes_s",
              "af_windows_s", "total_s"]:
        print(f"  {c:18s} b = {exponent(c):.2f}")
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.loglog(res.minutes, res.total_s, "o-", color="#3b6fb6", label=f"total, b = {exponent('total_s'):.2f}")
    ax.loglog(res.minutes, res.total_s.iloc[0] * res.minutes / res.minutes.iloc[0], ":", color="#999", label="linear")
    ax.set(xlabel="recording length [min]", ylabel="time [s]")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "benchmark_speed.png", dpi=150)


if __name__ == "__main__":
    main()
