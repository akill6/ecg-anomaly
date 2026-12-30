"""Step 5d: do not alarm on noisy stretches (are the record-to-record false alarms noise?).

    python scripts/build_quality.py --features data/processed --data-dir data/raw/mitdb
    python scripts/build_quality.py --features data/processed_svdb --data-dir data/raw/svdb
    python scripts/research/phase12_noise_gate.py --features data/processed --ext data/processed_svdb

The gate (a rule on the beat's signal quality) is CHOSEN on the development records only
(out-of-fold scores); DS2 and SVDB report what it does. Table also lists the gates that were not
chosen, so you can see the whole trade-off. Takes a few minutes.
Writes results/gate_summary.csv and gate.png.
"""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_anomaly.features import load_dataset
from ecg_anomaly.stream.gating import GATES, evaluate_gates

COL = {"MIT-BIH DS2": "#3b6fb6", "SVDB": "#e08a2c"}


def figure(res, path, target=10):
    d = res[res.target_per_h == target]
    gates = list(GATES)
    sets = list(d.dataset.unique())
    sel = d[d.selected_on_dev].gate.iloc[0]
    labels = [f"{g}{' *' if g == sel else ''}" for g in gates]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    w = 0.8 / len(sets)
    for ax, col, title in ((axes[0], "oracle_sens_episode", f"Episode sensitivity at {target:g} false episodes/h"),
                           (axes[1], "records_over_3x", f"Share of records with > 3x the wanted false alarms"),
                           (axes[2], "anomalous_beats_gated", "Share of anomalous beats suppressed")):
        for i, s in enumerate(sets):
            v = [d[(d.dataset == s) & (d.gate == g)][col].iloc[0] for g in gates]
            ax.bar(np.arange(len(gates)) + (i - (len(sets) - 1) / 2) * w, v, w, color=COL.get(s, "#888"), label=s)
        ax.set_xticks(np.arange(len(gates)), labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Noise gating  (* = gate chosen on development data)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--ext", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--targets", type=float, nargs="*", default=[2, 10, 30])
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    table, _, durations = load_dataset(args.features)
    q = pd.read_csv(Path(args.features) / "quality.csv.gz", dtype={"record": str})
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    sets = {"MIT-BIH DS2": (table[table.split == "test"].reset_index(drop=True), durations)}
    quality = {"dev": q, "MIT-BIH DS2": q}
    if args.ext:
        ext, _, ext_dur = load_dataset(args.ext)
        sets["SVDB"] = (ext.reset_index(drop=True), ext_dur)
        quality["SVDB"] = pd.read_csv(Path(args.ext) / "quality.csv.gz", dtype={"record": str})
    res = evaluate_gates(dev, durations, sets, quality, n_seeds=args.seeds, targets=tuple(args.targets))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "gate_summary.csv", index=False)
    mid = sorted(args.targets)[len(args.targets) // 2]
    figure(res, out / "gate.png", mid)
    cols = ["dataset", "gate", "selected_on_dev", "target_per_h", "beats_gated", "anomalous_beats_gated",
            "oracle_sens_episode", "oracle_sens_episode_S", "transfer_ratio", "records_over_3x",
            "record_p90_false_per_hour"]
    print(res[res.target_per_h == mid][cols].round(3).to_string(index=False))
    print(f"\nSaved to {out}/ (gate_summary.csv, gate.png)")


if __name__ == "__main__":
    main()
