"""Step 23: better numbers to tell windows without an ECG from real ECG (experiment, app unchanged).

    python scripts/research/phase23_quality.py selftest
    python scripts/research/phase23_quality.py download-2017          # once: PhysioNet Challenge 2017
    python scripts/research/phase23_quality.py eval                   # needs the noise of phase22 (download-noise)

Each 10 s window gets four numbers: kurtosis and beat-shape correlation (as in phase22), the agreement
of two different beat detectors, and the share of 5-40 Hz power that lies at 5-15 Hz (the QRS band).
A logistic regression combines them. It learns "ECG or noise" from DS1 and the first half of the
noise; no beat or rhythm labels are used.

Fixed BEFORE the results:
  window rule : at most 1 % of real ECG windows lost on each of DS2, AFDB, NSRDB, LTDB and
                Challenge 2017 (classes N, A, O); at least 90 % of the unseen halves of em, ma and
                synthetic noise caught.
  warning     : a 10 min stretch is "doubtful" when more than 30 % of its windows are flagged; at
                most 1 % of real LTDB stretches may be warned and at least 90 % of the noise stretches.
LTDB and Challenge 2017 played no part in any earlier choice. Challenge 2017 "noisy" records are only
reported: the label means "too noisy to classify", not "no ECG". Ventricular flutter / fibrillation is
counted separately.
"""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase22_noise as p22  # noqa: E402

from ecg_anomaly.data import DS1, DS2, load_record  # noqa: E402
from ecg_anomaly.preprocessing import preprocess  # noqa: E402
from ecg_anomaly.stream.af_report import rpeak_times  # noqa: E402
from ecg_anomaly.stream.rhythm import load_rhythms  # noqa: E402

FS, WIN_S = p22.FS, p22.WIN_S
OUT = Path("results/noise23")
CACHE = OUT / "cache_v1"
FEATURES = ["log_kurtosis", "beat_corr", "agreement", "qrs_power"]
MATCH_S = 0.15                       # two detectors found the same beat
STRETCH_S, STRETCH_SHARE = 600.0, 0.30
SIMPLE_RULE = (6.0, 0.90)            # rule 'both' of phase22, unchanged
PHYSIONET = "https://physionet.org/files/challenge-2017/1.0.0/"
REAL_SETS = ("ds2", "afdb", "nsrdb", "ltdb", "c17")


def second_peaks(y, fs: float = FS, block_s: float = WIN_S, margin_s: float = 3.0) -> np.ndarray:
    """Beat times [s] of a second, independent detector (XQRS of the wfdb package).

    Run on one window at a time (with a margin): XQRS learns its thresholds from the start of what
    it is given, so over a long piece one noisy minute would blind it to the good signal after it.
    """
    from wfdb.processing import xqrs_detect
    times, block, margin, one = [], int(block_s * fs), int(margin_s * fs), int(fs)
    for a in range(0, len(y), block):
        lo, hi = max(a - margin, 0), min(a + block + margin, len(y))
        part = y[lo:hi]
        if len(part) < 5 * fs:
            continue
        # typical height of one second: a single spike does not change it (XQRS expects millivolts)
        scale = np.median([np.abs(part[i:i + one]).max() for i in range(0, len(part) - one + 1, one)])
        if not scale > 0:
            continue
        try:
            p = np.asarray(xqrs_detect(part / scale, fs=fs, verbose=False), dtype=int) + lo
        except Exception:                                # it gives up on some noise: no beats
            continue
        times.append(p[(p >= a) & (p < a + block)] / fs)
    return np.concatenate(times) if times else np.array([])


def agreement(a: np.ndarray, b: np.ndarray, tol: float = MATCH_S) -> float:
    """Matched beats / all different beats of two sorted lists of beat times."""
    i = j = matched = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            matched, i, j = matched + 1, i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    every = len(a) + len(b) - matched
    return matched / every if every else 0.0


def features(signal) -> pd.DataFrame:
    """The four numbers of every 10 s window that has a signal."""
    t = p22.window_table(signal)
    x = np.nan_to_num(np.asarray(signal, dtype=float))
    y = preprocess(x, FS)
    first = rpeak_times(x, FS, "r")["time_s"].to_numpy()
    second = second_peaks(y)
    w = int(WIN_S * FS)
    freq = np.fft.rfftfreq(w, 1 / FS)
    qrs, wide = (freq >= 5) & (freq <= 15), (freq >= 5) & (freq <= 40)
    agree, power = [], []
    for s in t["start"]:
        a = int(round(s * FS))
        pick = lambda p: p[(p >= s) & (p < s + WIN_S)]   # noqa: E731
        agree.append(agreement(pick(first), pick(second)))
        spec = np.abs(np.fft.rfft(y[a:a + w])) ** 2
        power.append(float(spec[qrs].sum() / spec[wide].sum()) if spec[wide].sum() > 0 else 0.0)
    t["agreement"], t["qrs_power"] = agree, power
    t["log_kurtosis"] = np.log(np.maximum(t["sharpness"], 1.0))
    return t


def cached(source: str, record: str, make) -> pd.DataFrame:
    """Features of one record, kept on disk so an interrupted run goes on where it stopped."""
    f = CACHE / f"{source}_{record}.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"record": str, "label": str})
    t = make()
    t["source"], t["record"] = source, record
    CACHE.mkdir(parents=True, exist_ok=True)
    t.to_csv(f, index=False)
    return t


def physionet_windows(db: str, path: str, names: list, hours: float) -> pd.DataFrame:
    out = []
    for i, n in enumerate(names, 1):
        def make(n=n):
            rec = load_record(n, path, target_fs=FS)
            rh = load_rhythms(n, path)
            t = features(rec.signal[: int(hours * 3600 * FS)])
            t["vf"] = False
            for _, r in rh[rh.rhythm.isin(p22.VF_NOTES)].iterrows():
                t.loc[(t.start < r.end_s) & (t.start + WIN_S > r.start_s), "vf"] = True
            return t
        try:
            out.append(cached(db, f"{n}_{hours:g}h", make).assign(record=n))
            print(f"[{db} {i}/{len(names)}] {n}: {len(out[-1])} windows", flush=True)
        except Exception as e:
            print(f"[{db} {i}/{len(names)}] {n}: skipped ({e})")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def c17_windows(path: str) -> pd.DataFrame:
    """Challenge 2017: short single-lead records with one label each (N, A, O, ~ noisy)."""
    import wfdb
    root = Path(path)
    refs = sorted(root.rglob("REFERENCE-v3.csv"))
    heas = {p.stem: p for p in root.rglob("*.hea")}
    if not refs or not heas:
        print(f"No Challenge 2017 data in {path}: run the stage download-2017 first.")
        return pd.DataFrame()
    labels = pd.read_csv(refs[0], header=None, names=["record", "label"], dtype=str)
    done = CACHE / "c17_all.csv"
    if done.exists():
        return pd.read_csv(done, dtype={"record": str, "label": str})
    out, failed = [], []
    for i, (name, label) in enumerate(zip(labels.record, labels.label), 1):
        if i % 500 == 0 or i == len(labels):
            print(f"[c17 {i}/{len(labels)}]", flush=True)
        if name not in heas:
            continue
        try:
            rec = wfdb.rdrecord(str(heas[name].with_suffix("")))
            sig = resample_poly(np.asarray(rec.p_signal[:, 0], dtype=float), int(FS), int(rec.fs))
            if len(sig) < WIN_S * FS:
                continue
            t = features(sig)
        except Exception as e:
            failed.append((name, str(e)))
            continue
        t["source"], t["record"], t["label"], t["vf"] = "c17", name, label, False
        out.append(t)
    if failed:
        print(f"[c17] {len(failed)} records could not be read, first: {failed[0]}")
    if not out:
        return pd.DataFrame()
    table = pd.concat(out, ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    table.to_csv(done, index=False)
    return table


def noise_windows(noise_dir: str) -> pd.DataFrame:
    """Same sources and tune / test halves (alternating 5 min blocks) as phase22."""
    import wfdb
    sources = {"synthetic": p22.synthetic_noise()}
    for name in ("em", "ma", "bw"):
        if not (Path(noise_dir) / f"{name}.hea").exists():
            sys.exit(f"No noise record {name} in {noise_dir}: run phase22_noise.py download-noise first.")
        rec = wfdb.rdrecord(str(Path(noise_dir) / name))
        sources[name] = resample_poly(np.asarray(rec.p_signal[:, 0], dtype=float), int(FS), int(rec.fs))
    out = []
    for name, sig in sources.items():
        t = cached("noise", name, lambda sig=sig: features(sig))
        t["source"] = name
        t["part"] = np.where((t["start"] // 300) % 2 == 0, "tune", "test")
        out.append(t)
    return pd.concat(out, ignore_index=True)


def fit(ecg: pd.DataFrame, noise: pd.DataFrame):
    """Model and threshold. The threshold comes from records the model had not seen while scoring them."""
    data = pd.concat([ecg.assign(y=0, group=ecg["record"].astype(str)),
                      noise.assign(y=1, group=noise["source"] + "_" + (noise["start"] // 300).astype(str))],
                     ignore_index=True)
    X, y = data[FEATURES].to_numpy(dtype=float), data["y"].to_numpy()

    def model():
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))

    prob = np.full(len(data), np.nan)
    for train, test in GroupKFold(n_splits=5).split(X, y, data["group"]):
        prob[test] = model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    thr = float(np.quantile(prob[y == 0], 1 - p22.MAX_LOSS, method="higher"))
    return model().fit(X, y), thr


def warned(t: pd.DataFrame, flag: np.ndarray, min_windows: int) -> pd.Series:
    """One True / False per 10 min stretch (stretches with too few windows are not judged)."""
    g = t.assign(flag=flag, stretch=(t["start"] // STRETCH_S).astype(int)).groupby(["record", "stretch"])["flag"]
    share = g.mean()[g.size() >= min_windows]
    return share > STRETCH_SHARE


def judge_windows(sets: dict, noise: pd.DataFrame, flag_of) -> str:
    ok, complete = True, True
    for name in ("ds1", *REAL_SETS):
        t = sets.get(name)
        if t is None or not len(t):
            print(f"  {name}: no data")
            complete = False
            continue
        real = t[~t["vf"].astype(bool)]
        if name == "c17":
            real = real[real["label"] != "~"]
        flag = pd.Series(flag_of(real), index=real.index)
        worst = flag.groupby(real["record"]).mean()
        extra = "" if name == "c17" else f", worst record {worst.idxmax()} {worst.max():.1%}"
        note = " (training)" if name == "ds1" else ""
        print(f"  {name}: real ECG wrongly flagged {flag.mean():.2%} of {len(real)} windows{extra}{note}")
        if name != "ds1" and flag.mean() > p22.MAX_LOSS:
            ok = False
    allsets = [t for t in sets.values() if len(t)]
    vf = pd.concat([t[t["vf"].astype(bool)] for t in allsets])
    if len(vf):
        print(f"  ventricular flutter/fibrillation: {flag_of(vf).mean():.0%} of {len(vf)} windows flagged")
    for name in ("em", "ma", "synthetic", "bw"):
        g = noise[(noise["source"] == name) & (noise["part"] == "test")]
        caught = flag_of(g).mean()
        print(f"  noise {name}: caught {caught:.0%} of {len(g)} windows")
        if name in p22.NOISE_MUST_CATCH and caught < p22.MIN_CAUGHT:
            ok = False
    c = sets.get("c17")
    if c is not None and len(c) and (c["label"] == "~").any():
        g = c[c["label"] == "~"]
        print(f"  c17 'noisy' records (report only): {flag_of(g).mean():.0%} of {len(g)} windows flagged")
    return "FAIL" if not ok else "PASS" if complete else "INCOMPLETE (data missing)"


def judge_warning(sets: dict, noise: pd.DataFrame, flag_of) -> str:
    ltdb = sets.get("ltdb")
    complete = ltdb is not None and len(ltdb) > 0
    ok = True
    for name in ("ds2", "afdb", "nsrdb", "ltdb"):
        t = sets.get(name)
        if t is None or not len(t):
            continue
        real = t[~t["vf"].astype(bool)]
        w = warned(real, flag_of(real), 30)
        note = "" if name == "ltdb" else " (seen before, for information)"
        if not len(w):
            print(f"  {name}: no stretch long enough to judge")
            complete = complete and name != "ltdb"
            continue
        print(f"  {name}: real 10 min stretches warned {int(w.sum())} of {len(w)} ({w.mean():.2%}){note}")
        if name == "ltdb" and w.mean() > p22.MAX_LOSS:
            ok = False
    hits, total = 0, 0
    for name in p22.NOISE_MUST_CATCH:
        g = noise[(noise["source"] == name) & (noise["part"] == "test")].assign(record=name)
        w = warned(g, flag_of(g), 15)
        print(f"  noise {name}: stretches warned {int(w.sum())} of {len(w)}")
        hits, total = hits + int(w.sum()), total + len(w)
    if not total or hits / total < p22.MIN_CAUGHT:
        ok = False
    return "FAIL" if not ok else "PASS" if complete else "INCOMPLETE (no LTDB)"


def judge(sets: dict, noise: pd.DataFrame) -> dict:
    tune_ecg = sets["ds1"][~sets["ds1"]["vf"].astype(bool)]
    tune_noise = noise[(noise["part"] == "tune") & noise["source"].isin(p22.NOISE_MUST_CATCH)]
    model, thr = fit(tune_ecg, tune_noise)
    weights = model[-1].coef_[0]
    print("\nModel weights (positive: looks more like noise): "
          + ", ".join(f"{n} {w:+.2f}" for n, w in zip(FEATURES, weights)))

    def by_model(t):
        return model.predict_proba(t[FEATURES].to_numpy(dtype=float))[:, 1] > thr if len(t) else np.zeros(0, bool)

    def by_simple(t):
        return p22.flags(t, SIMPLE_RULE)

    results = {}
    for label, f, kind in (("window rule: model", by_model, judge_windows),
                           ("warning: model", by_model, judge_warning),
                           ("warning: simple rule of phase22", by_simple, judge_warning)):
        print(f"\n{label}")
        results[label] = kind(sets, noise, f)
        print("  RESULT:", results[label])
    return results


def selftest() -> int:
    t = np.arange(int(300 * FS)) / FS
    phase = t % 0.8
    ecg = (np.exp(-((phase - 0.3) / 0.012) ** 2) + 0.2 * np.exp(-((phase - 0.55) / 0.05) ** 2)
           + np.random.default_rng(1).normal(0, 0.01, len(t)))
    a, b = features(ecg), features(p22.synthetic_noise(300))
    for name, v in (("made-up ECG", a), ("noise", b)):
        print(f"{name:12s}", ", ".join(f"{f} {v[f].median():.2f}" for f in FEATURES))
    good = a["agreement"].median() > 0.95 and b["agreement"].median() < 0.8 and a["qrs_power"].median() > b["qrs_power"].median()
    print("SELFTEST:", "OK" if good else "FAILED")
    return 0 if good else 1


def download_2017(dest: str) -> None:
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=True)
    for name in ("REFERENCE-v3.csv", "training2017.zip"):
        if not (d / name).exists():
            print(f"Downloading {name} ...", flush=True)
            urllib.request.urlretrieve(PHYSIONET + name, d / (name + ".part"))
            (d / (name + ".part")).replace(d / name)
    with zipfile.ZipFile(d / "training2017.zip") as z:
        z.extractall(d)
    print(f"Done: {sum(1 for _ in d.rglob('*.hea'))} records in {d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["selftest", "download-2017", "eval"])
    ap.add_argument("--mitdb", default="data/raw/mitdb")
    ap.add_argument("--afdb", default="data/raw/afdb")
    ap.add_argument("--nsrdb", default="data/raw/nsrdb")
    ap.add_argument("--ltdb", default="data/raw/ltdb")
    ap.add_argument("--noise", default="data/raw/nstdb")
    ap.add_argument("--c17", default="data/raw/challenge2017")
    ap.add_argument("--hours", type=float, default=6.0, help="first N hours of every long record")
    a = ap.parse_args()
    if a.stage == "selftest":
        sys.exit(selftest())
    if a.stage == "download-2017":
        download_2017(a.c17)
        return
    noise = noise_windows(a.noise)
    sets = {"ds1": physionet_windows("ds1", a.mitdb, DS1, a.hours),
            "ds2": physionet_windows("ds2", a.mitdb, DS2, a.hours)}
    for db, path in (("afdb", a.afdb), ("nsrdb", a.nsrdb), ("ltdb", a.ltdb)):
        sets[db] = physionet_windows(db, path, sorted(p.stem for p in Path(path).glob("*.hea")), a.hours)
    if not len(sets["ds1"]):
        sys.exit(f"No DS1 records in {a.mitdb}: nothing to train on.")
    sets["c17"] = c17_windows(a.c17)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([*sets.values(), noise], ignore_index=True).to_csv(OUT / "windows.csv", index=False)
    judge(sets, noise)
    print(f"\nSaved to {OUT / 'windows.csv'}")


if __name__ == "__main__":
    main()
