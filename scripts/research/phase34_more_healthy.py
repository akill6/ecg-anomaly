"""Do more healthy people make the autoencoders better? (NSRDB alone vs NSRDB + Fantasia)

    python scripts/research/phase34_more_healthy.py           # needs data/raw/{mitdb,nsrdb} and torch
    python scripts/research/phase34_more_healthy.py --quick   # short run, only to see that it works

Downloads Fantasia (40 healthy people, about 300 MB) if it is missing. "old" is the detector the app
uses (models/detector_deep.npz, only read). "new" is trained the same way with Fantasia added.
Writes only into runs/phase34/. The rule for replacing the model was fixed before the first run.
European ST-T, DS2, SVDB and LTDB are not used.
"""

import argparse
import inspect
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score

from ecg_anomaly.data import AAMI_MAP, EcgRecord, download_database
from ecg_anomaly.data.mitbih import DS1, PACED
from ecg_anomaly.deep.context import (
    DEMO_RECORD,
    FS,
    build_set,
    feature_autoencoder,
    features,
    load_slice,
    records_of,
    train,
)
from ecg_anomaly.deep.data import split_records
from ecg_anomaly.demo.core import NORM, WINDOW
from ecg_anomaly.demo.deep import (
    DeepDetector,
    _centre_error,
    _feature_error,
    load_deep,
    save_deep,
)
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features.dataset import list_records
from ecg_anomaly.stream.episodes import episode_sweep, threshold_for_episode_rate, threshold_grid

NETS = ("wide", "masked", "features")
MIN_GAIN = 0.01          # DS1 AUPRC the new model must add to replace the old one


def load_fantasia(name, folder, hours):
    """The ECG channel of a Fantasia record with its beat annotations, at 250 Hz."""
    import wfdb

    path = str(Path(folder) / name)
    rec = wfdb.rdrecord(path)
    ecg = [i for i, s in enumerate(rec.sig_name) if "ECG" in s.upper()]
    if not ecg:
        raise SystemExit(f"{name}: no ECG channel among {rec.sig_name}")
    channel = ecg[0]
    ann = wfdb.rdann(path, "ecg")
    symbols, samples = np.asarray(ann.symbol), np.asarray(ann.sample, dtype=int)
    n = min(len(rec.p_signal), int(hours * 3600 * rec.fs))
    keep = np.isin(symbols, list(AAMI_MAP)) & (samples < n)
    symbols, samples = symbols[keep], samples[keep]
    signal = np.nan_to_num(rec.p_signal[:n, channel])
    ratio = Fraction(FS / float(rec.fs)).limit_denominator(1000)
    signal = resample_poly(signal, ratio.numerator, ratio.denominator)
    samples = np.clip(np.round(samples * FS / rec.fs).astype(int), 0, len(signal) - 1)
    return EcgRecord(name, FS, signal, "ECG", samples, symbols)


def fantasia_split(names):
    """Young and old separately: a fifth is for the final check, a fifth for early stopping."""
    rng = np.random.default_rng(0)
    parts = {"train": [], "stop": [], "test": []}
    for group in ("y", "o"):
        g = [n for n in sorted(names) if n[2] == group]
        rng.shuffle(g)
        k = max(1, len(g) // 5)
        parts["test"] += g[:k]
        parts["stop"] += g[k:2 * k]
        parts["train"] += g[2 * k:]
    return parts


def errors(det, x, h):
    return {"wide": _centre_error(det.wide, x, False).mean(),
            "masked": _centre_error(det.masked, x, True).mean(),
            "features": _feature_error(det.features, h).mean()}


def weights_of(net):
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def fit(x, h, tr, va, epochs):
    print("training: wide", flush=True)
    wide = train(x[tr], x[va], 16, False, epochs)
    print("training: masked", flush=True)
    masked = train(x[tr], x[va], 8, True, epochs)
    print("training: features", flush=True)
    error = feature_autoencoder(h[tr], h[va], 6)
    net = inspect.getclosurevars(error).nonlocals["net"]
    return DeepDetector(weights_of(wide), weights_of(masked), weights_of(net), pd.DataFrame(), len(tr))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--model", default="models/detector_deep.npz")
    ap.add_argument("--out", default="runs/phase34")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hours, epochs, cap = (0.2, 2, 4000) if a.quick else (3.0, 40, 80000)
    for folder in ("mitdb", "nsrdb"):
        if not list_records(raw / folder):
            raise SystemExit(f"{raw / folder} is empty: run scripts/download_data.py --db {folder} "
                             f"--dest {raw / folder}")
    old = load_deep(a.model)

    failed = download_database("fantasia", raw / "fantasia", required=("hea", "dat", "ecg"))
    fan = [n for n in list_records(raw / "fantasia") if re.fullmatch(r"f[12][yo]\d\d", n)]
    if failed or len(fan) < 40:
        raise SystemExit(f"Fantasia is incomplete ({len(fan)} of 40): run the same command again.")
    parts = fantasia_split(fan)

    print("healthy people: NSRDB", flush=True)
    names = [n for n in list_records(raw / "nsrdb") if n != DEMO_RECORD]
    nsr, nx = build_set(load_slice(n, raw / "nsrdb", 2.0, hours) for n in names)
    fit_p, val_p = split_records(names, 0.2, seed=0)          # the same split as the app's model
    print("healthy people: Fantasia", flush=True)
    ft, fx = build_set(load_fantasia(n, raw / "fantasia", hours) for n in fan)

    table = pd.concat([nsr, ft], ignore_index=True)
    x = np.concatenate([nx, fx])
    h = np.concatenate([features(nsr), features(ft)])
    who, normal = table.record.to_numpy(), table.cls.to_numpy() == "N"
    share = float(normal[len(nsr):].mean())
    if share < 0.8:
        raise SystemExit(f"only {share:.0%} of the Fantasia beats match an annotation: stop")

    def beats(people, limit, seed=0):
        idx = np.flatnonzero(np.isin(who, people) & normal)
        return np.random.default_rng(seed).choice(idx, min(len(idx), limit), replace=False)

    path = out / ("detector_deep_quick.npz" if a.quick else "detector_deep_new.npz")
    if path.exists() and not a.quick:
        print(f"using the already trained {path} (delete it to train again)")
        new = load_deep(path)
    else:
        new = fit(x, h, beats(fit_p + parts["train"], cap),
                  beats(val_p + parts["stop"], cap // 4), epochs)

    # ---- quality on DS1, both models on the same beats
    print("DS1", flush=True)
    durations = {}

    def seen(records):
        for rec in records:
            durations[rec.name] = len(rec.signal) / rec.fs
            yield rec

    ds1 = [r for r in DS1 if r not in PACED]
    ds1 = ds1[:4] if a.quick else ds1
    dt, dx = build_set(seen(records_of(raw / "mitdb", ds1)))
    normed = make_variants(dt, [NORM], WINDOW)[NORM]
    scores, quality = {}, {}
    for key, det in (("old", old), ("new", new)):
        s = scores[key] = det.score(dt, normed, dx[:, 0])
        sweep = episode_sweep(dt, s, durations, threshold_grid(dt, s, 80))
        row = threshold_for_episode_rate(sweep, 10.0)
        quality[key] = {**auc_scores(dt.cls.to_numpy(), s), "found": float(row.sens_episode),
                        "false_h": float(row.false_episodes_per_hour)}
        if key == "new":
            new.sweep = sweep
    save_deep(new, path)

    cls, rec = dt.cls.to_numpy(), dt.record.to_numpy()
    use = np.isin(cls, ("N", "S", "V", "F"))
    y = np.isin(cls, ("S", "V", "F")).astype(int)
    groups = [np.flatnonzero((rec == r) & use) for r in sorted(set(rec))]
    rng, diff = np.random.default_rng(0), []
    for _ in range(50 if a.quick else 1000):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].any():
            diff.append(average_precision_score(y[idx], scores["new"][idx])
                        - average_precision_score(y[idx], scores["old"][idx]))
    low, high = np.percentile(diff, [2.5, 97.5])

    # ---- over-fitting: error on people the model did not train on / error on its own people
    held = {"NSRDB held out": beats(val_p, 10000), "Fantasia test": beats(parts["test"], 10000)}
    own = {"old": beats(fit_p, 10000, 1), "new": beats(fit_p + parts["train"], 10000, 1)}
    lines = ["phase34: more healthy people" + ("  (QUICK RUN, numbers mean nothing)" if a.quick else ""),
             f"training people: old {len(fit_p)}, new {len(fit_p) + len(parts['train'])}",
             f"Fantasia test people: {' '.join(parts['test'])}", "",
             "held-out error / training error (1 = no gap)",
             f"{'':8}{'net':10}{'train':>9}{'NSRDB':>9}{'ratio':>7}{'Fantasia':>10}{'ratio':>7}"]
    for key, det in (("old", old), ("new", new)):
        t = errors(det, x[own[key]], h[own[key]])
        n, f = (errors(det, x[i], h[i]) for i in held.values())
        for net in NETS:
            lines.append(f"{key:8}{net:10}{t[net]:9.4f}{n[net]:9.4f}{n[net] / t[net]:7.2f}"
                         f"{f[net]:10.4f}{f[net] / t[net]:7.2f}")
    lines += ["", "DS1 (episodes found at about 10 false alarm episodes per hour)",
              f"{'':8}{'AUPRC':>8}{'AUROC':>8}{'found':>8}{'false/h':>9}"]
    for key, q in quality.items():
        lines.append(f"{key:8}{q['auprc']:8.3f}{q['auroc']:8.3f}{q['found']:8.3f}{q['false_h']:9.1f}")
    gain = quality["new"]["auprc"] - quality["old"]["auprc"]
    better = gain >= MIN_GAIN and quality["new"]["found"] >= quality["old"]["found"]
    lines += ["", f"AUPRC new - old: {gain:+.3f}  (95% interval over records {low:+.3f} .. {high:+.3f})",
              f"rule: AUPRC +{MIN_GAIN} or more and not fewer episodes -> "
              + ("REPLACE (discuss first)" if better else "KEEP THE OLD MODEL")]
    text = "\n".join(lines)
    print("\n" + text)
    (out / ("report_quick.txt" if a.quick else "report.txt")).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
