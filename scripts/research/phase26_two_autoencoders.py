"""Two autoencoders, both trained on healthy people only: can they beat the Isolation Forest?

    python scripts/research/phase26_two_autoencoders.py      # needs data/processed, data/processed_nsrdb, torch

1. The 1D-CNN autoencoder of the beat shape (the best setting of phase25 if results/phase25_cv.csv
   exists, else DWT db2, latent 4).
2. A small autoencoder of the 29 beat and rhythm features (the ones the Isolation Forest uses,
   normalised to the patient's own previous beats).
The score adds the logarithms of the two reconstruction errors. The size of the second network and
the weight between them are chosen on MIT-BIH DS1 only. DS2, and SVDB if data/processed_svdb
exists, are only reported. Writes results/phase26.txt.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from phase25_ae_improve import errors, forest, quality

from ecg_anomaly.deep.autoencoder import fit_autoencoder
from ecg_anomaly.deep.data import split_records
from ecg_anomaly.demo.ae import ae_inputs, calibrate_causal, reconstruct
from ecg_anomaly.demo.core import NORM, WINDOW
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features import FEATURE_SETS, load_dataset

SIZES = (3, 6, 10)
ALPHAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)      # weight of the rhythm autoencoder


def features(table):
    cols = FEATURE_SETS["all"]
    x = make_variants(table.reset_index(drop=True), [NORM], WINDOW)[NORM][cols].to_numpy(float)
    return np.clip(np.nan_to_num(x), -10, 10).astype(np.float32)


def feature_autoencoder(train, val, size, epochs=80, seed=0):
    torch.manual_seed(seed)
    n = train.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(n, 20), torch.nn.GELU(), torch.nn.Linear(20, size),
                              torch.nn.Linear(size, 20), torch.nn.GELU(), torch.nn.Linear(20, n))
    opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-5)
    t, v = torch.as_tensor(train), torch.as_tensor(val)
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        for idx in torch.randperm(len(t)).split(512):
            opt.zero_grad()
            torch.nn.functional.smooth_l1_loss(net(t[idx]), t[idx]).backward()
            opt.step()
        with torch.no_grad():
            loss = torch.nn.functional.smooth_l1_loss(net(v), v).item()
        if loss < best - 1e-5:
            best, state, wait = loss, {k: w.clone() for k, w in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait == 8:
                break
    net.load_state_dict(state)

    def error(x):
        with torch.no_grad():
            r = net(torch.as_tensor(x)).numpy()
        return ((x - r) ** 2).mean(1)

    error.net = net
    return error


def best_shape_setting():
    path = Path("results/phase25_cv.csv")
    if path.exists():
        r = pd.read_csv(path).sort_values("auprc", ascending=False).iloc[0]
        return dict(input=r["input"], latent=int(r["latent"]), part=r["part"],
                    weight=float(r["rhythm_weight"]), score=r["score"])
    return dict(input="db2", latent=4, part="mean", weight=1.0, score="per-record")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--healthy", default="data/processed_nsrdb")
    ap.add_argument("--ext", default="data/processed_svdb")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()

    table, beats, _ = load_dataset(a.features)
    healthy, h_beats, _ = load_dataset(a.healthy)
    masks = {"DS1": table.split.isin(["train", "val"]).to_numpy(), "DS2": table.split.eq("test").to_numpy()}
    sets = {name: (table[m].reset_index(drop=True), beats[m]) for name, m in masks.items()}
    if (Path(a.ext) / "features.csv.gz").exists():
        t, b, _ = load_dataset(a.ext)
        sets["SVDB"] = (t, b)

    who, normal = healthy.record.to_numpy(), healthy.cls.to_numpy() == "N"
    fit_p, val_p = split_records(sorted(set(who)), 0.2, seed=0)
    tr, va = np.isin(who, fit_p) & normal, np.isin(who, val_p) & normal

    cfg = best_shape_setting()
    print(f"beat-shape autoencoder: {cfg}", flush=True)
    x = ae_inputs(healthy, h_beats, cfg["input"])
    model, _ = fit_autoencoder(x[tr], x[va], latent=cfg["latent"], epochs=a.epochs, patience=8, seed=0)
    weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    shape = {}
    for name, (t, b) in sets.items():
        inp = ae_inputs(t, b, cfg["input"])
        e, rhythm = errors(inp, reconstruct(weights, inp))
        raw = e[cfg["part"]] + cfg["weight"] * rhythm
        shape[name] = calibrate_causal(raw, t.record.to_numpy()) if cfg["score"] == "per-record" else raw

    feats = {name: features(t) for name, (t, _) in sets.items()}
    h = features(healthy)
    dev = sets["DS1"][0]
    cls, rec = dev.cls.to_numpy(), dev.record.to_numpy()
    groups = np.array_split(np.random.default_rng(0).permutation(sorted(set(rec))), 4)
    best = None
    for size in SIZES:
        print(f"feature autoencoder, size {size}", flush=True)
        error = feature_autoencoder(h[tr], h[va], size)
        second = {name: error(f) for name, f in feats.items()}
        for alpha in ALPHAS:
            s = {n: np.log(shape[n] + 1e-9) + alpha * np.log(second[n] + 1e-9) for n in sets}
            q = quality(cls, rec, groups, s["DS1"])
            if best is None or q["auprc"] > best[0]["auprc"]:
                best = (q, size, alpha, s)

    print("Isolation Forest ...", flush=True)
    others = [n for n in sets if n != "DS1"]
    oof, _ = forest(feats["DS1"], rec, feats["DS1"][:1])
    test = {n: forest(feats["DS1"], rec, feats[n])[1] for n in others}

    q, size, alpha, s = best
    lines = [f"chosen on DS1: feature autoencoder size {size}, weight {alpha}; shape autoencoder {cfg}", ""]
    for name, dev_score, scores in (("two autoencoders (healthy only)", s["DS1"], s),
                                    ("Isolation Forest", oof, test)):
        d = quality(cls, rec, groups, dev_score)
        line = f"{name:32s} DS1 AUPRC {d['auprc']:.3f} AUROC {d['auroc']:.3f}"
        for n in others:
            m = auc_scores(sets[n][0].cls.to_numpy(), scores[n])
            line += f" | {n} AUPRC {m['auprc']:.3f} AUROC {m['auroc']:.3f}"
        lines.append(line)
    text = "\n".join(lines) + "\n"
    Path("results").mkdir(exist_ok=True)
    Path("results/phase26.txt").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
