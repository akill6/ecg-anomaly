"""Autoencoders that see the neighbouring beats, trained on healthy people only. App unchanged.

    python scripts/research/phase28_context_ae.py     # needs data/raw/{mitdb,nsrdb,svdb,ltdb} and torch

* wide:   2.4 s around the beat (125 Hz) plus the two rhythm ratios, reconstructed as a whole.
* masked: the same, but the beat in the middle is hidden and has to be restored from its
          neighbours; the score is the error of the hidden part.
They are scored alone, together, and together with the autoencoder of the 29 features (phase26).
Everything is chosen on MIT-BIH DS1 (mean AUPRC over four patient groups). DS2 and SVDB are
reported. LTDB is looked at once, only for the chosen combination and the Isolation Forest.
Writes results/phase28.txt, results/phase28_cv.csv and results/phase28_ltdb.txt.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from phase25_ae_improve import forest, quality
from phase26_two_autoencoders import feature_autoencoder, features
from prepare_healthy import DEMO_RECORD, load_slice

from ecg_anomaly.data import load_record
from ecg_anomaly.data.mitbih import DS1, DS2, PACED
from ecg_anomaly.deep.autoencoder import Conv1dAE
from ecg_anomaly.deep.data import rhythm_channels
from ecg_anomaly.deep.data import split_records as split_patients
from ecg_anomaly.demo.ae import calibrate_causal
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features.dataset import ensure_sparsity_columns, list_records, record_table
from ecg_anomaly.preprocessing import preprocess

HALF = 300                          # samples at 250 Hz on each side of the R peak: 1.2 s
LENGTH = HALF                       # window length after keeping every second sample
CENTRE = slice(150 - 31, 150 + 56)  # 0.25 s before to 0.45 s after the R peak, at 125 Hz
LATENTS = (8, 16, 32)


def windows(signal, samples):
    """2.4 s around every R peak at 125 Hz, each with zero mean and unit variance."""
    y = np.pad(signal, HALF, mode="edge")
    idx = samples[:, None] + np.arange(0, 2 * HALF, 2)[None, :]
    w = y[idx].astype(np.float32)
    w -= w.mean(1, keepdims=True)
    return w / np.maximum(w.std(1, keepdims=True), 1e-6)


def build_set(records):
    """``records``: EcgRecord objects. Returns the beat table and the network input (n, 3, 300)."""
    tables, waves, shapes = [], [], []
    for rec in records:
        table, beats = record_table(rec)
        shapes.append(beats.astype(np.float32))
        waves.append(windows(preprocess(rec.signal, rec.fs), table["sample"].to_numpy()))
        tables.append(table)
        print(f"    {rec.name}: {len(table)} beats", flush=True)
    table = pd.concat(tables, ignore_index=True)
    wave = np.concatenate(waves)
    ratios = rhythm_channels(table, 1.0)[:, :, None] * np.ones((1, 1, LENGTH), np.float32)
    x = np.concatenate([wave[:, None, :], ratios.astype(np.float32)], axis=1)
    beats = np.concatenate(shapes)                     # the short z-scored beats, for the features
    return ensure_sparsity_columns(table, beats), x


def hide(x):
    x = x.clone()
    x[:, 0, CENTRE] = 0.0
    return x


def loss_of(model, batch, masked):
    if masked:
        return ((model(hide(batch))[:, 0, CENTRE] - batch[:, 0, CENTRE]) ** 2).mean()
    d = (model(batch) - batch) ** 2
    return d[:, 0].mean() + d[:, 1:].mean()


def train(x_train, x_val, latent, masked, epochs, seed=0):
    torch.manual_seed(seed)
    model = Conv1dAE(3, LENGTH, latent)
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-5)
    xt, xv = torch.from_numpy(x_train), torch.from_numpy(x_val)
    best, state, wait = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(xt)).split(512):
            opt.zero_grad()
            loss_of(model, xt[idx], masked).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = np.mean([loss_of(model, b, masked).item() for b in xv.split(1024)])
        print(f"    epoch {epoch + 1}: {val:.4f}", flush=True)
        if val < best - 1e-5:
            best, state, wait = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait == 6:
                break
    model.load_state_dict(state)
    return model


def beat_errors(model, x, masked):
    """Per beat: error of the central beat, of its worst 10 %, of the whole window, of the ratios."""
    out = {k: [] for k in ("centre", "worst10", "whole", "rhythm")}
    with torch.no_grad():
        for b in torch.from_numpy(x).split(1024):
            d = (model(hide(b) if masked else b) - b) ** 2
            c = d[:, 0, CENTRE]
            out["centre"].append(c.mean(1))
            out["worst10"].append(c.topk(max(c.shape[1] // 10, 1), dim=1).values.mean(1))
            out["whole"].append(d[:, 0].mean(1))
            out["rhythm"].append(d[:, 1:].mean((1, 2)))
    return {k: torch.cat(v).numpy().astype(float) for k, v in out.items()}


def score_of(err, table, cfg):
    raw = err[cfg["part"]] + cfg["weight"] * err["rhythm"]
    return calibrate_causal(raw, table.record.to_numpy()) if cfg["score"] == "per-record" else raw


def records_of(folder, names=None, hours=None):
    names = names or list_records(folder)
    for name in names:
        rec = load_record(name, folder, target_fs=250.0)
        if hours:
            n = int(hours * 3600 * rec.fs)
            keep = rec.ann_samples < n
            rec.signal = rec.signal[:n]
            rec.ann_samples, rec.ann_symbols = rec.ann_samples[keep], rec.ann_symbols[keep]
        yield rec


def describe(name, sets, scores, cls_of):
    line = f"{name:34s}"
    for n in sets:
        if n == "DS1":
            continue
        m = auc_scores(cls_of[n], scores[n])
        line += f" | {n} AUPRC {m['auprc']:.3f} AUROC {m['auroc']:.3f}"
    return line


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--healthy-hours", type=float, default=3.0)
    ap.add_argument("--ltdb-hours", type=float, default=4.0)
    ap.add_argument("--max-train", type=int, default=80000)
    ap.add_argument("--latent", type=int, nargs="*", default=list(LATENTS))
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    raw = Path(a.raw)
    print("healthy people", flush=True)
    names = [n for n in list_records(raw / "nsrdb") if n != DEMO_RECORD]
    healthy, hx = build_set(load_slice(n, raw / "nsrdb", 2.0, a.healthy_hours) for n in names)
    who, normal = healthy.record.to_numpy(), healthy.cls.to_numpy() == "N"
    fit_p, val_p = split_patients(sorted(set(who)), 0.2, seed=0)
    rng = np.random.default_rng(0)
    tr = np.flatnonzero(np.isin(who, fit_p) & normal)
    va = np.flatnonzero(np.isin(who, val_p) & normal)
    tr = rng.choice(tr, min(len(tr), a.max_train), replace=False)
    va = rng.choice(va, min(len(va), a.max_train // 4), replace=False)

    sets = {}
    for name, folder, recs in (("DS1", "mitdb", [r for r in DS1 if r not in PACED]),
                               ("DS2", "mitdb", [r for r in DS2 if r not in PACED]),
                               ("SVDB", "svdb", None)):
        if (raw / folder).is_dir() and list_records(raw / folder):
            print(name, flush=True)
            sets[name] = build_set(records_of(raw / folder, recs))
    cls_of = {n: t.cls.to_numpy() for n, (t, _) in sets.items()}
    dev = sets["DS1"][0]
    cls, rec = cls_of["DS1"], dev.record.to_numpy()
    groups = np.array_split(np.random.default_rng(0).permutation(sorted(set(rec))), 4)

    def q(score):
        return quality(cls, rec, groups, score)

    Path("results").mkdir(exist_ok=True)
    rows, best, models = [], {}, {}
    for kind, masked in (("wide", False), ("masked", True)):
        for latent in a.latent:
            print(f"training: {kind}, latent {latent}", flush=True)
            model = train(hx[tr], hx[va], latent, masked, a.epochs)
            errs = {n: beat_errors(model, x, masked) for n, (_, x) in sets.items()}
            parts = ("centre", "worst10") if masked else ("centre", "worst10", "whole")
            for part in parts:
                for weight in (0.0, 1.0, 3.0):
                    for how in ("raw", "per-record"):
                        cfg = dict(part=part, weight=weight, score=how)
                        s = score_of(errs["DS1"], dev, cfg)
                        rows.append(dict(kind=kind, latent=latent, **cfg, **q(s)))
                        if kind not in best or rows[-1]["auprc"] > best[kind][0]:
                            scores = {n: score_of(errs[n], t, cfg) for n, (t, _) in sets.items()}
                            best[kind] = (rows[-1]["auprc"], scores, dict(latent=latent, **cfg))
                            models[kind] = (model, masked, cfg)
            pd.DataFrame(rows).to_csv("results/phase28_cv.csv", index=False)

    print("autoencoders of the features", flush=True)
    feats = {n: features(t) for n, (t, _) in sets.items()}
    h = features(healthy)
    feature_ae = {size: feature_autoencoder(h[tr], h[va], size) for size in (3, 6, 10)}
    second = {size: {n: f(feats[n]) for n in sets} for size, f in feature_ae.items()}

    log = {k: {n: np.log(best[k][1][n] + 1e-9) for n in sets} for k in best}
    shapes = {"wide": {"wide": 1.0}, "masked": {"masked": 1.0}}
    for w in (0.5, 1.0, 2.0):
        shapes[f"wide + {w} masked"] = {"wide": 1.0, "masked": w}
    found = {}
    for label, mix in shapes.items():
        base = {n: sum(w * log[k][n] for k, w in mix.items()) for n in sets}
        family = "wide + masked" if len(mix) > 1 else label
        options = [(family, label, None, 0.0, base)]
        for size in second:
            for alpha in (0.25, 0.5, 1.0, 2.0, 4.0):
                s = {n: base[n] + alpha * np.log(second[size][n] + 1e-9) for n in sets}
                options.append((family + " + features", label, size, alpha, s))
        for fam, lab, size, alpha, s in options:
            value = q(s["DS1"])["auprc"]
            if fam not in found or value > found[fam][0]:
                found[fam] = (value, lab, size, alpha, s, mix)

    print("Isolation Forest", flush=True)
    oof, _ = forest(feats["DS1"], rec, feats["DS1"][:1])
    iforest = {n: forest(feats["DS1"], rec, feats[n])[1] for n in sets if n != "DS1"}

    winner = max(found, key=lambda f: found[f][0])
    lines = ["All settings chosen on DS1. " + f"wide: {best['wide'][2]}; masked: {best['masked'][2]}", ""]
    for fam, (value, lab, size, alpha, s, _) in sorted(found.items(), key=lambda kv: -kv[1][0]):
        lines.append(describe(fam, sets, s, cls_of) + f" | DS1 AUPRC {value:.3f}"
                     + (f"  ({lab}; features size {size}, weight {alpha})" if size else f"  ({lab})"))
    lines.append(describe("Isolation Forest", sets, iforest, cls_of) + f" | DS1 AUPRC {q(oof)['auprc']:.3f}")
    lines.append(f"\nchosen on DS1: {winner}")
    text = "\n".join(lines) + "\n"
    Path("results/phase28.txt").write_text(text)
    print("\n" + text)

    once = Path("results/phase28_ltdb.txt")
    if once.exists():
        print(f"{once} exists: LTDB is looked at only once.")
        return
    if not ((raw / "ltdb").is_dir() and list_records(raw / "ltdb")):
        print("no data/raw/ltdb: the final check was skipped")
        return
    print("LTDB (the chosen combination only)", flush=True)
    table, x = build_set(records_of(raw / "ltdb", hours=a.ltdb_hours))
    _, lab, size, alpha, _, mix = found[winner]
    s = 0.0
    for kind, w in mix.items():
        model, masked, cfg = models[kind]
        s = s + w * np.log(score_of(beat_errors(model, x, masked), table, cfg) + 1e-9)
    f = features(table)
    if size:
        s = s + alpha * np.log(feature_ae[size](f) + 1e-9)
    lines = [f"LTDB, first {a.ltdb_hours:g} h of each record, one look"]
    for name, score in ((winner, s), ("Isolation Forest", forest(feats["DS1"], rec, f)[1])):
        m = auc_scores(table.cls.to_numpy(), score)
        lines.append(f"{name:34s} AUPRC {m['auprc']:.3f} AUROC {m['auroc']:.3f}")
    once.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
