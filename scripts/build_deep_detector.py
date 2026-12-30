"""Train the autoencoders of the research mode and save them for the app.

    python scripts/build_deep_detector.py     # needs data/raw/{mitdb,nsrdb,svdb} and torch

The same networks, seeds and settings as the combination chosen on DS1 in phase28. Weights are
trained on healthy people (MIT-BIH Normal Sinus Rhythm) without labels; DS1 is used for the
false-alarm table of the threshold. Writes models/detector_deep.npz (numbers only).
LTDB is not touched.
"""

import argparse
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "research"))  # research modules

import numpy as np
from phase26_two_autoencoders import feature_autoencoder, features
from phase28_context_ae import build_set, records_of, train
from prepare_healthy import DEMO_RECORD, load_slice

from ecg_anomaly.data.mitbih import DS1, DS2, PACED
from ecg_anomaly.deep.data import split_records
from ecg_anomaly.demo.core import NORM, WINDOW
from ecg_anomaly.demo.deep import DeepDetector, save_deep
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features.dataset import list_records
from ecg_anomaly.stream.episodes import episode_sweep, threshold_grid

PHASE28 = {"DS1": 0.710, "DS2": 0.609, "SVDB": 0.540}


def weights_of(net):
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="models/detector_deep.npz")
    ap.add_argument("--healthy-hours", type=float, default=3.0)
    ap.add_argument("--max-train", type=int, default=80000)
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    raw = Path(a.raw)

    print("healthy people", flush=True)
    names = [n for n in list_records(raw / "nsrdb") if n != DEMO_RECORD]
    healthy, hx = build_set(load_slice(n, raw / "nsrdb", 2.0, a.healthy_hours) for n in names)
    who, normal = healthy.record.to_numpy(), healthy.cls.to_numpy() == "N"
    fit_p, val_p = split_records(sorted(set(who)), 0.2, seed=0)
    rng = np.random.default_rng(0)
    tr = np.flatnonzero(np.isin(who, fit_p) & normal)
    va = np.flatnonzero(np.isin(who, val_p) & normal)
    tr = rng.choice(tr, min(len(tr), a.max_train), replace=False)
    va = rng.choice(va, min(len(va), a.max_train // 4), replace=False)

    print("training: wide", flush=True)
    wide = train(hx[tr], hx[va], 16, False, a.epochs)
    print("training: masked", flush=True)
    masked = train(hx[tr], hx[va], 8, True, a.epochs)
    print("training: features", flush=True)
    h = features(healthy)
    error = feature_autoencoder(h[tr], h[va], 6)
    feature_net = inspect.getclosurevars(error).nonlocals["net"]    # the network behind the function

    det = DeepDetector(weights_of(wide), weights_of(masked), weights_of(feature_net), None, len(tr))
    durations = {}

    def seen(records):
        for rec in records:
            durations[rec.name] = len(rec.signal) / rec.fs
            yield rec

    for name, folder, recs in (("DS1", "mitdb", [r for r in DS1 if r not in PACED]),
                               ("DS2", "mitdb", [r for r in DS2 if r not in PACED]),
                               ("SVDB", "svdb", None)):
        if not ((raw / folder).is_dir() and list_records(raw / folder)):
            continue
        print(name, flush=True)
        table, x = build_set(seen(records_of(raw / folder, recs)))
        normed = make_variants(table, [NORM], WINDOW)[NORM]
        score = det.score(table, normed, x[:, 0])
        m = auc_scores(table.cls.to_numpy(), score)
        print(f"  {name}: AUPRC {m['auprc']:.3f} AUROC {m['auroc']:.3f} "
              f"(phase28 AUPRC {PHASE28[name]:.3f})", flush=True)
        if name == "DS1":
            det.sweep = episode_sweep(table, score, durations, threshold_grid(table, score, 80))
    path = save_deep(det, a.out)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
