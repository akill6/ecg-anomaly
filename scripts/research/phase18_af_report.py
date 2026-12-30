"""Step 11: AF warning on AFDB: specificity, ROC and onset delay.

    python scripts/research/phase18_af_report.py --data-dir data/raw/afdb

Same rule as before and NOT changed here (mad_rel > 0.084, 30 s windows, 5 s step). Only the
R peaks are needed (no model), taken chunk by chunk from the signal; results are cached per record
in results/af_report_cache/. Writes results/af_report.csv, af_roc.csv, af_onsets.csv, af_report.png.
"""

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ecg_anomaly.data import load_record
from ecg_anomaly.stream.af import AF_FEATURE, AF_THRESHOLD, rr_windows
from ecg_anomaly.stream.af_report import af_operating_report, rpeak_times
from ecg_anomaly.stream.rhythm import load_rhythms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/afdb")
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    cache = out / "af_report_cache"
    cache.mkdir(parents=True, exist_ok=True)
    names = args.records or sorted(p.stem for p in Path(args.data_dir).glob("*.hea"))
    wins, rhythms = [], {}
    for i, name in enumerate(names, 1):
        f = cache / f"{name}.pkl"
        if f.exists():
            w, rh = pickle.loads(f.read_bytes())
        else:
            try:
                rec = load_record(name, args.data_dir, target_fs=250.0)
                rh = load_rhythms(name, args.data_dir)
            except Exception as e:
                print(f"[{i}/{len(names)}] {name}: skipped ({e})")
                continue
            t = rpeak_times(rec.signal, rec.fs, name)
            w = rr_windows(t, {name: len(rec.signal) / rec.fs})
            f.write_bytes(pickle.dumps((w, rh)))
        wins.append(w)
        rhythms[name] = rh
        print(f"[{i}/{len(names)}] {name}: {len(w)} windows")
    windows = pd.concat(wins, ignore_index=True)
    summary, roc, onsets = af_operating_report(windows, rhythms, AF_THRESHOLD, AF_FEATURE)
    pd.DataFrame([summary]).to_csv(out / "af_report.csv", index=False)
    roc.to_csv(out / "af_roc.csv", index=False)
    onsets.to_csv(out / "af_onsets.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].plot(roc.fpr, roc.tpr, lw=2, color="#3b6fb6")
    ax[0].plot([1 - summary["specificity"]], [summary["sensitivity"]], "o", color="#c0392b",
               label=f"rule {AF_THRESHOLD}: sens {summary['sensitivity']:.2f}, spec {summary['specificity']:.2f}")
    ax[0].plot([0, 1], [0, 1], ":", color="#999")
    ax[0].set(xlabel="1 - specificity", ylabel="sensitivity",
              title=f"ROC (30 s windows), AUROC {summary['auroc']:.3f}")
    ax[0].legend(frameon=False, loc="lower right")
    d = onsets[~onsets.from_start & onsets.found].delay_s
    ax[1].hist(d.clip(upper=300), bins=30, color="#e08a2c")
    ax[1].set(xlabel="delay from annotated onset to the end of the first alarmed window [s] (clipped at 300)",
              ylabel="AF intervals", title=f"Onset delay, median {summary['onset_delay_median_s']:.0f} s")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "af_report.png", dpi=150)
    pd.set_option("display.width", 200)
    print()
    for k, v in summary.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    main()
