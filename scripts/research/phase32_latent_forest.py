"""Latent vectors of the autoencoder -> Isolation Forest: better than the app's forest? App unchanged.

    python scripts/research/phase32_latent_forest.py    # needs models/detector_dct.pkl, detector_deep.npz
                                               # and data/raw/{mitdb,svdb,ltdb}

The codes in the middle of the two trained networks (wide: 16 numbers, masked: 8) are given to an
Isolation Forest, alone or together with the app's features, as they are or relative to the
previous 300 beats of the patient. The variant (or no change) is chosen on DS1: sensitivity at 10
false episodes per hour, every DS1 patient scored by a forest that never saw it. All forests,
the baseline included, are fitted the same way on the same DS1 beats.

FIXED IN ADVANCE: accepted only if at 10 false episodes per hour sensitivity is higher than the
baseline on DS2 and on SVDB and not lower on LTDB.
Writes results/phase32.txt.
"""

import argparse
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
from phase29_metrics import rank_metrics, run
from phase30_equal_alarms import interval
from phase31_premature import at_rate

from ecg_anomaly.data.mitbih import DS1, DS2, PACED
from ecg_anomaly.demo.ae import _conv, _relu
from ecg_anomaly.demo.core import WINDOW
from ecg_anomaly.demo.deep import CENTRE, DeepDetector, load_deep, net_input
from ecg_anomaly.demo.store import load_detector
from ecg_anomaly.features.dataset import list_records
from ecg_anomaly.features.normalize import per_record_normalize
from ecg_anomaly.models import BaselineScorer

RATE = 10.0
BASE = "app features"
SHOWN = ("sensitivity", "precision", "f1", "recall_S", "recall_V", "recall_F",
         "episode_sensitivity", "false_episodes_per_hour")


def encode(w, x):
    """The latent code of ``deep.autoencoder.Conv1dAE`` in NumPy."""
    out = []
    for i in range(0, len(x), 512):
        h = x[i : i + 512]
        for layer, stride, pad in (("enc.0", 2, 3), ("enc.2", 2, 2), ("enc.4", 2, 2)):
            h = _relu(_conv(h, w[layer + ".weight"], w[layer + ".bias"], stride, pad))
        out.append(h.reshape(len(h), -1) @ w["to_latent.weight"].T + w["to_latent.bias"])
    return np.concatenate(out)


@dataclass
class Collector(DeepDetector):
    """Stands in for the research detector inside the app's analysis and keeps what it is given."""
    cols: list = field(default_factory=list)
    kept: list = field(default_factory=list)

    def score(self, table, normed, waves):
        x = net_input(table, waves)
        hidden = x.copy()
        hidden[:, 0, CENTRE] = 0.0
        z = np.concatenate([encode(self.wide, x), encode(self.masked, hidden)], axis=1)
        self.kept.append((normed[self.cols].to_numpy(float), z))
        return np.zeros(len(table))


def collect(deep, cols, folder, names, hours=None):
    """Beat table and the input matrix of every variant."""
    base = {f.name: getattr(deep, f.name) for f in fields(DeepDetector)}
    col = Collector(**base, cols=cols)
    tables, _, durations, _ = run({"c": col}, folder, names, hours)
    table = tables["c"][["record", "time_s", "cls"]].copy()
    feats = np.concatenate([k[0] for k in col.kept])
    z = np.concatenate([k[1] for k in col.kept])
    assert len(table) == len(feats) == len(z)
    names_z = [f"z{i}" for i in range(z.shape[1])]
    zt = pd.DataFrame(z, columns=names_z)
    zt["record"] = table["record"].to_numpy()
    zrel = per_record_normalize(zt, names_z, window=WINDOW)[names_z].to_numpy(float)
    zrel = np.clip(np.nan_to_num(zrel), -10, 10)
    x = {BASE: feats, "latent": z, "latent, relative": zrel,
         "features + latent": np.hstack([feats, z]),
         "features + latent, relative": np.hstack([feats, zrel])}
    return table, x, durations["c"]


def forest_scores(x_fit, x):
    models = [BaselineScorer("iforest", seed=s, n_estimators=200).fit(x_fit) for s in range(5)]
    return np.mean([m.score(x) for m in models], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--models", default="models")
    ap.add_argument("--ltdb-hours", type=float, default=4.0)
    a = ap.parse_args()
    raw, models = Path(a.raw), Path(a.models)
    cols = load_detector(models / "detector_dct.pkl").cols
    deep = load_deep(models / "detector_deep.npz")

    print("DS1 (choosing the variant)", flush=True)
    names = [r for r in DS1 if r not in PACED]
    ds1, x1, dur1 = collect(deep, cols, raw / "mitdb", names)
    folds = np.array_split(np.random.default_rng(0).permutation(names), 4)
    cv = {}
    for v, x in x1.items():
        score = np.empty(len(ds1))
        for held in folds:
            m = ds1.record.isin(held).to_numpy()
            score[m] = forest_scores(x[~m], x[m])
        t = ds1.assign(x=score)
        cv[v] = at_rate(t, dur1, "x", RATE)[0]["sensitivity"]
        print(f"  {v}: {cv[v]:.3f}", flush=True)
    best = max(cv, key=cv.get)
    lines = ["DS1 sensitivity at 10 false episodes/h:"] + [f"  {k}: {v:.3f}" for k, v in cv.items()]
    lines += [f"chosen on DS1: {best}", ""]

    if best == BASE:
        lines.append("The latent vectors do not help on DS1: rejected, the test sets were not looked at.")
    else:
        passed = {}
        for title, folder, records, hours in (
                ("DS2", "mitdb", [r for r in DS2 if r not in PACED], None),
                ("SVDB", "svdb", None, None), ("LTDB", "ltdb", None, a.ltdb_hours)):
            if not ((raw / folder).is_dir() and list_records(raw / folder)):
                lines.append(f"{title}: no data/raw/{folder}, skipped\n")
                continue
            print(title, flush=True)
            t, x, dur = collect(deep, cols, raw / folder, records or list_records(raw / folder), hours)
            t["base"] = forest_scores(x1[BASE], x[BASE])
            t["new"] = forest_scores(x1[best], x[best])
            got = {c: at_rate(t, dur, c, RATE) for c in ("base", "new")}
            lines.append(f"{title} ({t.record.nunique()} records)" + " " * 12 + f"{BASE:>16s}{'new':>12s}")
            for k in ("auroc", "auprc"):
                lines.append(f"  {k:26s}" + "".join(
                    f"{rank_metrics(t.cls.to_numpy(), t[c].to_numpy())[k]:14.3f}" for c in got))
            for k in SHOWN:
                lines.append(f"  {k:26s}" + "".join(f"{got[c][0][k]:14.3f}" for c in got))
            lo, hi = interval(t, {c: got[c][1] for c in got}, "new", "base", 2000)
            lines.append(f"  sensitivity new - baseline, 95 %: [{lo:+.3f}, {hi:+.3f}]\n")
            gain = got["new"][0]["sensitivity"] - got["base"][0]["sensitivity"]
            passed[title] = gain >= 0 if title == "LTDB" else gain > 0
        ok = len(passed) == 3 and all(passed.values())
        lines.append(f"VERDICT by the rule fixed in advance: {'ACCEPTED' if ok else 'NOT ACCEPTED'} {passed}")

    Path("results").mkdir(exist_ok=True)
    text = "\n".join(lines)
    Path("results/phase32.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
