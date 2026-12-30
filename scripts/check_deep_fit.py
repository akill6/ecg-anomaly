"""Over- and underfitting check of the autoencoders used in the app (models/detector_deep.npz).

    python scripts/check_deep_fit.py            # needs data/raw/{mitdb,nsrdb,svdb} and torch
    python scripts/check_deep_fit.py --quick    # a few minutes, only to see that everything runs

Same data preparation, networks, seeds and stopping rule as scripts/build_deep_detector.py.
The app's detector file is read, never changed. Four questions:

1. app model: error of the SHIPPED weights on people it trained on, on healthy people held out,
   and on normal beats of other databases;
2. learning curves: training and validation error after every epoch (the app's setting);
3. new people: 4-fold split by person, so every healthy subject is held out once;
4. more people: held-out error and DS1 AUPRC when training on fewer subjects.

Underfitting is judged against a linear model (PCA or ridge regression) on the same held-out beats.
The verdict limits below were fixed before the first run. Every finished step is saved in
docs/results/deep_fit/, so an interrupted run continues where it stopped (--fresh starts again).
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "research"))  # research modules
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from phase26_two_autoencoders import features
from phase28_context_ae import CENTRE, build_set, hide, loss_of, records_of
from prepare_healthy import DEMO_RECORD, load_slice

from ecg_anomaly.data.mitbih import DS1, DS2, PACED
from ecg_anomaly.deep.autoencoder import Conv1dAE
from ecg_anomaly.deep.data import split_records
from ecg_anomaly.demo.core import NORM, WINDOW
from ecg_anomaly.demo.deep import (DeepDetector, _centre_error, _feature_error, feature_matrix,
                                   load_deep)
from ecg_anomaly.evaluation.experiment import make_variants
from ecg_anomaly.evaluation.metrics import auc_scores
from ecg_anomaly.features.dataset import list_records

NETS = ("wide", "masked", "features")
LATENT = {"wide": 16, "masked": 8, "features": 6}
TITLE = {"wide": "Wide", "masked": "Masked", "features": "Features"}
GOOD, BAD = 1.2, 1.5            # held-out / training error: limits of the verdict


# ---------------------------------------------------------------- training (as in the app)
def feature_net(n, size):
    nn = torch.nn
    return nn.Sequential(nn.Linear(n, 20), nn.GELU(), nn.Linear(20, size), nn.Linear(size, 20),
                         nn.GELU(), nn.Linear(20, n))


def mean_loss(kind, model, x):
    """The training loss of this network, averaged over all beats of ``x``."""
    total = 0.0
    with torch.no_grad():
        for b in torch.as_tensor(x).split(1024):
            if kind == "features":
                value = torch.nn.functional.smooth_l1_loss(model(b), b)
            else:
                value = loss_of(model, b, kind == "masked")
            total += value.item() * len(b)
    return total / len(x)


def fit(kind, x_train, x_val, epochs, seed=0):
    """phase28.train / phase26.feature_autoencoder, recording the error after every epoch."""
    torch.manual_seed(seed)
    if kind == "features":
        model, rate, patience = feature_net(x_train.shape[1], LATENT[kind]), 2e-3, 8
    else:
        model, rate, patience = Conv1dAE(3, x_train.shape[2], LATENT[kind]), 1e-3, 6
    opt = torch.optim.Adam(model.parameters(), rate, weight_decay=1e-5)
    xt = torch.from_numpy(x_train)
    # a fixed part of the training beats, measured like the validation beats (without dropout etc.)
    probe = x_train[np.random.default_rng(1).permutation(len(x_train))[:10000]]
    history, best, state, wait = [], np.inf, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(xt)).split(512):
            opt.zero_grad()
            b = xt[idx]
            if kind == "features":
                loss = torch.nn.functional.smooth_l1_loss(model(b), b)
            else:
                loss = loss_of(model, b, kind == "masked")
            loss.backward()
            opt.step()
        model.eval()
        history.append((epoch, mean_loss(kind, model, probe), mean_loss(kind, model, x_val)))
        print(f"    epoch {epoch}: train {history[-1][1]:.4f}  validation {history[-1][2]:.4f}",
              flush=True)
        if history[-1][2] < best - 1e-5:
            best, state, wait = history[-1][2], {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait == patience:
                break
    model.load_state_dict(state)
    return model, history


def linear_baseline(kind, x_train, x_test):
    """The same loss for a linear model: PCA of the same size, or ridge regression for 'masked'."""
    a = x_train[np.random.default_rng(2).permutation(len(x_train))[:20000]]
    if kind == "masked":
        def split(x):
            visible = np.ones(x.shape[2], bool)
            visible[CENTRE] = False
            inp = np.concatenate([x[:, 0, visible], x[:, 1:, 0]], axis=1).astype(float)
            return np.column_stack([inp, np.ones(len(x))]), x[:, 0, CENTRE].astype(float)
        xa, ya = split(a)
        w = np.linalg.solve(xa.T @ xa + 1.0 * np.eye(xa.shape[1]), xa.T @ ya)
        xt, yt = split(x_test)
        return float(((xt @ w - yt) ** 2).mean())
    flat = a.reshape(len(a), -1).astype(float)
    mean = flat.mean(0)
    basis = np.linalg.svd(flat - mean, full_matrices=False)[2][:LATENT[kind]]
    test = x_test.reshape(len(x_test), -1).astype(float)
    back = (test - mean) @ basis.T @ basis + mean
    if kind == "features":
        d = np.abs(back - test)
        return float(np.where(d < 1, 0.5 * d ** 2, d - 0.5).mean())
    d = ((back - test) ** 2).reshape(x_test.shape)
    return float(d[:, 0].mean() + d[:, 1:].mean())


def numpy_weights(net):
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


# ---------------------------------------------------------------- bookkeeping
class Store:
    def __init__(self, folder, fresh):
        if fresh and folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder

    def step(self, name, make):
        path = self.folder / f"{name}.json"
        if path.exists():
            print(f"{name}: already done", flush=True)
            return json.loads(path.read_text())
        print(f"{name} ...", flush=True)
        start = time.time()
        result = make()
        path.write_text(json.dumps(result))
        print(f"{name}: done in {(time.time() - start) / 60:.1f} min", flush=True)
        return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--model", default="models/detector_deep.npz")
    ap.add_argument("--out", default="docs/results/deep_fit")
    ap.add_argument("--figure", default="docs/img/fig_autoencoder_fit.png")
    ap.add_argument("--healthy-hours", type=float, default=3.0)
    ap.add_argument("--max-train", type=int, default=80000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--quick", action="store_true", help="2 epochs, few beats, separate folder")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.max_train = 2, 3000
        a.out, a.figure = "results/deep_fit_quick", "results/deep_fit_quick/figure.png"
    raw = Path(a.raw)
    for folder in (raw / "nsrdb", raw / "mitdb", raw / "svdb"):
        if not list_records(folder):
            raise SystemExit(f"no records in {folder}")
    app = load_deep(a.model)
    store = Store(Path(a.out), a.fresh)

    print("healthy people", flush=True)
    names = [n for n in list_records(raw / "nsrdb") if n != DEMO_RECORD]
    healthy, hx = build_set(load_slice(n, raw / "nsrdb", 2.0, a.healthy_hours) for n in names)
    who, normal = healthy.record.to_numpy(), healthy.cls.to_numpy() == "N"
    data = {"wide": hx, "masked": hx, "features": features(healthy)}
    people = sorted(set(who))

    def beats(group, limit, rng):
        idx = np.flatnonzero(np.isin(who, group) & normal)
        return rng.choice(idx, min(len(idx), limit), replace=False)

    # the split of the app: same calls in the same order as build_deep_detector
    fit_p, val_p = split_records(people, 0.2, seed=0)
    rng = np.random.default_rng(0)
    tr = beats(fit_p, a.max_train, rng)
    va = beats(val_p, a.max_train // 4, rng)

    # ---- 2. learning curves of the app's setting
    def curve(kind):
        model, history = fit(kind, data[kind][tr], data[kind][va], a.epochs)
        shipped = (feature_net(data[kind].shape[1], LATENT[kind]) if kind == "features"
                   else Conv1dAE(3, hx.shape[2], LATENT[kind]))
        shipped.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in getattr(app, kind).items()})
        shipped.eval()
        return {"history": history, "epoch_limit": a.epochs,
                "retrained_val": mean_loss(kind, model, data[kind][va]),
                "app_val": mean_loss(kind, shipped, data[kind][va]),
                "app_train": mean_loss(kind, shipped, data[kind][tr])}

    curves = {k: store.step(f"curve_{k}", lambda k=k: curve(k)) for k in NETS}

    # ---- 1. the shipped model on different people and databases
    def app_errors():
        sets = {"healthy, trained on": (healthy, hx, fit_p),
                "healthy, held out (validation)": (healthy, hx, val_p)}
        demo_t, demo_x = build_set([load_slice(DEMO_RECORD, raw / "nsrdb", 2.0, a.healthy_hours)])
        sets["healthy, never used (16265)"] = (demo_t, demo_x, [DEMO_RECORD])
        for label, folder, recs in (("MIT-BIH DS1", "mitdb", [r for r in DS1 if r not in PACED]),
                                    ("MIT-BIH DS2", "mitdb", [r for r in DS2 if r not in PACED]),
                                    ("SVDB", "svdb", None)):
            table, x = build_set(records_of(raw / folder, recs))
            sets[label] = (table, x, sorted(set(table.record)))
        rows = []
        for label, (table, x, group) in sets.items():
            normed = make_variants(table.reset_index(drop=True), [NORM], WINDOW)[NORM]
            ok = np.isin(table.record.to_numpy(), group) & (table.cls.to_numpy() == "N")
            err = {"wide": _centre_error(app.wide, x[ok], False),
                   "masked": _centre_error(app.masked, x[ok], True),
                   "features": _feature_error(app.features, feature_matrix(normed)[ok])}
            per = pd.DataFrame(err).groupby(table.record.to_numpy()[ok]).mean()
            rows.append({"group": label, "people": len(per), **per.median().to_dict()})
        return rows

    shipped = store.step("app_model", app_errors)

    # ---- 3. four folds by person
    order = list(np.random.default_rng(0).permutation(people))
    folds = [sorted(order[i::4]) for i in range(4)]
    dev = None

    def ds1():
        nonlocal dev
        if dev is None:
            table, x = build_set(records_of(raw / "mitdb", [r for r in DS1 if r not in PACED]))
            dev = table, x, make_variants(table, [NORM], WINDOW)[NORM]
        return dev

    def trained_on(train_people, val_people, test_people):
        rng = np.random.default_rng(0)
        i_tr = beats(train_people, a.max_train, rng)
        i_va = beats(val_people, a.max_train // 4, rng)
        i_te = beats(test_people, a.max_train // 4, rng)
        out, nets = {}, {}
        for kind in NETS:
            x = data[kind]
            model, history = fit(kind, x[i_tr], x[i_va], a.epochs)
            nets[kind] = numpy_weights(model)
            out[kind] = {"train": mean_loss(kind, model, x[i_tr[:20000]]),
                         "held_out": mean_loss(kind, model, x[i_te]),
                         "linear": linear_baseline(kind, x[i_tr], x[i_te]),
                         "best_epoch": int(min(history, key=lambda h: h[2])[0])}
        return out, nets

    def fold(k):
        rest = [p for p in people if p not in folds[k]]
        fit_part, val_part = split_records(rest, 0.2, seed=0)
        out, _ = trained_on(fit_part, val_part, folds[k])
        return {"people": [len(fit_part), len(val_part), len(folds[k])], "nets": out}

    results_f = [store.step(f"fold_{k + 1}", lambda k=k: fold(k)) for k in range(4)]

    # ---- 4. fewer training people (held out: fold 1; the validation people stay the same)
    test_part = folds[0]
    pool, val_part = split_records([p for p in people if p not in test_part], 0.2, seed=0)
    sizes = sorted({min(n, len(pool)) for n in (2, 4, 7, len(pool))})

    def size(n):
        out, nets = trained_on(pool[:n], val_part, test_part)
        table, x, normed = ds1()
        det = DeepDetector(nets["wide"], nets["masked"], nets["features"], None, n)
        score = det.score(table, normed, x[:, 0])
        return {"people": n, "nets": out, "ds1_auprc": float(auc_scores(table.cls.to_numpy(), score)["auprc"])}

    results_s = [store.step(f"size_{n}", lambda n=n: size(n)) for n in sizes]

    report(Path(a.out), curves, shipped, results_f, results_s)
    figure(Path(a.figure), curves, results_f, results_s)


def report(out, curves, shipped, folds, sizes):
    lines = ["Over- and underfitting of the app's autoencoders (scripts/check_deep_fit.py)", ""]
    lines += ["1. Shipped weights: error on normal beats (median over people of the mean error)",
              pd.DataFrame(shipped).to_string(index=False, float_format=lambda v: f"{v:.4f}"), ""]
    lines.append("2. Learning curves (training loss of each network)")
    for kind, c in curves.items():
        history = c["history"]
        best = min(history, key=lambda h: h[2])
        limit = " - still improving at the epoch limit" if best[0] == c["epoch_limit"] else ""
        lines.append(f"  {kind:9s} {len(history)} epochs, best {best[0]}: train {best[1]:.4f}, "
                     f"validation {best[2]:.4f}{limit}")
        lines.append(f"  {'':9s} shipped weights: train {c['app_train']:.4f}, validation "
                     f"{c['app_val']:.4f}; retrained validation {c['retrained_val']:.4f}")
    lines += ["", "3. New people, 4 folds (mean of folds)",
              f"  verdict limits for held-out / training: <= {GOOD} no marked overfitting, "
              f"<= {BAD} moderate, above: overfitting"]
    for kind in NETS:
        m = {key: float(np.mean([f["nets"][kind][key] for f in folds]))
             for key in ("train", "held_out", "linear")}
        gap = float(np.mean([f["nets"][kind]["held_out"] / f["nets"][kind]["train"] for f in folds]))
        fit_word = ("no marked overfitting" if gap <= GOOD else
                    "moderate overfitting" if gap <= BAD else "overfitting")
        under = ("not underfitted against a linear model" if m["held_out"] <= m["linear"]
                 else "WORSE than a linear model: underfitted")
        lines.append(f"  {kind:9s} train {m['train']:.4f}  held out {m['held_out']:.4f}  "
                     f"linear {m['linear']:.4f}  ratio {gap:.2f}: {fit_word}; {under}")
    lines += ["", "4. Fewer training people (held-out loss; DS1 AUPRC of the combined score)"]
    for s in sizes:
        errors = "  ".join(f"{k} {s['nets'][k]['held_out']:.4f}" for k in NETS)
        lines.append(f"  {s['people']:2d} people: {errors}  DS1 AUPRC {s['ds1_auprc']:.3f}")
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


def figure(path, curves, folds, sizes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    blue, orange, grey = "#0b5fa5", "#c2571a", "#8c8c8c"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    fig, grid = plt.subplot_mosaic([["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"], ["q", "q", "q"]],
                                   figsize=(7.2, 8.2), height_ratios=[1, 1, 1, 0.8], layout="constrained")
    ax = np.array([grid[k] for k in "abcdefghi"]).reshape(3, 3)
    for i, kind in enumerate(NETS):
        h = np.array(curves[kind]["history"])
        ax[0, i].plot(h[:, 0], h[:, 1], color=blue, label="training")
        ax[0, i].plot(h[:, 0], h[:, 2], color=orange, ls="--", label="validation")
        ax[0, i].set_title(f"{TITLE[kind]} autoencoder")
        ax[0, i].set_xlabel("epoch")
        ax[0, i].xaxis.set_major_locator(MaxNLocator(integer=True))
        for j, (key, colour, mark) in enumerate((("train", blue, "o"), ("held_out", orange, "s"),
                                                 ("linear", grey, "^"))):
            values = [f["nets"][kind][key] for f in folds]
            ax[1, i].plot(np.full(len(values), j) + np.linspace(-0.12, 0.12, len(values)), values,
                          mark, color=colour, ms=4)
            ax[1, i].hlines(np.mean(values), j - 0.25, j + 0.25, color=colour)
        ax[1, i].set_xticks(range(3), ["training", "held out", "linear"])
        ax[1, i].set_xlim(-0.6, 2.6)
        ax[1, i].set_ylim(0, 1.08 * max(f["nets"][kind][k] for f in folds for k in ("held_out", "linear", "train")))
        ax[1, i].set_xlabel("4 folds by person")
        n = [s["people"] for s in sizes]
        ax[2, i].plot(n, [s["nets"][kind]["train"] for s in sizes], "o-", color=blue)
        ax[2, i].plot(n, [s["nets"][kind]["held_out"] for s in sizes], "s--", color=orange)
        ax[2, i].set_xticks(n)
        ax[2, i].set_xlabel("training people")
    for row in range(3):
        ax[row, 0].set_ylabel("error (training loss)")
    q, n = grid["q"], [s["people"] for s in sizes]
    q.plot(n, [s["ds1_auprc"] for s in sizes], "o-", color="#3a3a3a")
    for x, s in zip(n, sizes):
        q.annotate(f"{s['ds1_auprc']:.3f}", (x, s["ds1_auprc"]), (0, 5), textcoords="offset points", ha="center")
    q.set(xticks=n, ylim=(0, 1), xlabel="training people", ylabel="DS1 AUPRC")
    q.set_title("Detection quality of the combined score")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
