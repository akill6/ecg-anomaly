"""Step 22: can windows WITHOUT an ECG (detached electrode, pure noise) be told from real ECG?

    python scripts/research/phase22_noise.py selftest                  # checks the script itself, no databases
    python scripts/research/phase22_noise.py download-noise            # once: MIT-BIH Noise Stress Test
    python scripts/research/phase22_noise.py eval

The program is NOT changed by this script. Every 10 s window gets two numbers: the kurtosis of the
filtered signal (sharp rare peaks give a large value) and the median correlation of its beats with
their own median shape. Thresholds are chosen on DS1 and the first half of the noise, then judged on
data that played no part in the choice. Rule fixed before looking at the results: DS2, AFDB and NSRDB
may each lose at most 1 % of real ECG windows, and at least 90 % of the unseen noise (electrode
motion, muscle, synthetic) must be caught. Ventricular flutter / fibrillation windows are counted
separately: they look like a wave without peaks and must never silently disappear.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

from ecg_anomaly.data import DS1, DS2, load_record
from ecg_anomaly.preprocessing import preprocess
from ecg_anomaly.stream.af_report import rpeak_times
from ecg_anomaly.stream.gaps import unreliable
from ecg_anomaly.stream.rhythm import load_rhythms

FS = 250.0
WIN_S = 10.0
OUT = Path("results/noise")
MAX_LOSS = 0.01
MIN_CAUGHT = 0.90
VF_NOTES = ("(VFL", "(VF")
NOISE_MUST_CATCH = ("em", "ma", "synthetic")      # bw (baseline wander) is only reported


def window_table(signal, fs: float = FS) -> pd.DataFrame:
    """start [s], kurtosis and beat-shape correlation of every 10 s window that has a signal."""
    x = np.asarray(signal, dtype=float)
    bad = unreliable(x, fs)
    x = np.nan_to_num(x)
    y = preprocess(x, fs)
    peaks = np.round(rpeak_times(x, fs, "r")["time_s"].to_numpy() * fs).astype(int)
    w, half = int(WIN_S * fs), int(0.25 * fs)
    rows = []
    for a in range(0, len(y) - w + 1, w):
        if bad[a:a + w].mean() > 0.5:             # flat or missing: already handled by the program
            continue
        p = peaks[(peaks >= a + half) & (peaks < a + w - half)]
        corr = 0.0
        if len(p) >= 4:
            beats = np.stack([y[i - half:i + half] for i in p])
            template = np.median(beats, axis=0)
            if template.std() > 0:
                corr = float(np.median([np.corrcoef(b, template)[0, 1] if b.std() > 0 else 0.0
                                        for b in beats]))
        rows.append((a / fs, float(kurtosis(y[a:a + w], fisher=False)), corr))
    return pd.DataFrame(rows, columns=["start", "sharpness", "beat_corr"])


def flags(t: pd.DataFrame, rule: tuple) -> np.ndarray:
    """True: the window does not look like an ECG. ``rule``: (kurtosis limit, correlation limit)."""
    tk, tc = rule
    out = np.ones(len(t), dtype=bool)
    if tk is not None:
        out &= t["sharpness"].to_numpy() < tk
    if tc is not None:
        out &= t["beat_corr"].to_numpy() < tc
    return out


def choose(ecg: pd.DataFrame, noise: pd.DataFrame) -> dict:
    """Thresholds of the three candidate rules from the tuning windows."""
    rules = {"kurtosis": (float(ecg["sharpness"].quantile(MAX_LOSS, interpolation="lower")), None),
             "correlation": (None, float(ecg["beat_corr"].quantile(MAX_LOSS, interpolation="lower")))}
    best, best_key = None, None
    for tk in np.arange(2.0, 12.01, 0.5):
        for tc in np.arange(0.20, 1.001, 0.05):
            rule = (float(tk), float(round(tc, 2)))
            if flags(ecg, rule).mean() > MAX_LOSS:
                continue
            key = (flags(noise, rule).mean(), -tk, -tc)
            if best_key is None or key > best_key:
                best, best_key = rule, key
    if best is not None:
        rules["both"] = best
    return rules


def synthetic_noise(seconds: float = 1800.0, seed: int = 0) -> np.ndarray:
    """White noise, then mains hum, then random drift: a third each."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS / 3)
    t = np.arange(n) / FS
    return np.r_[rng.normal(0, 0.3, n), 0.5 * np.sin(2 * np.pi * 50 * t) + rng.normal(0, 0.02, n),
                 np.cumsum(rng.normal(0, 0.02, n))]


def noise_windows(noise_dir: str) -> pd.DataFrame:
    """Noise windows; ``part`` is 'tune' or 'test' (halves of every source, alternating 5 min blocks)."""
    sources = {"synthetic": synthetic_noise()}
    try:
        import wfdb
        from scipy.signal import resample_poly
        for name in ("em", "ma", "bw"):
            rec = wfdb.rdrecord(str(Path(noise_dir) / name))
            sig = np.asarray(rec.p_signal[:, 0], dtype=float)
            sources[name] = resample_poly(sig, int(FS), int(rec.fs))
    except FileNotFoundError:
        print(f"No noise records in {noise_dir}: run the stage download-noise first.")
    out = []
    for name, sig in sources.items():
        t = window_table(sig)
        t["source"] = name
        t["part"] = np.where((t["start"] // 300) % 2 == 0, "tune", "test")
        out.append(t)
    return pd.concat(out, ignore_index=True)


def ecg_windows(db: str, path: str, names: list, hours: float) -> pd.DataFrame:
    out = []
    for i, n in enumerate(names, 1):
        try:
            rec = load_record(n, path, target_fs=FS)
            rh = load_rhythms(n, path)
        except Exception as e:
            print(f"[{db} {i}/{len(names)}] {n}: skipped ({e})")
            continue
        t = window_table(rec.signal[: int(hours * 3600 * FS)])
        t["vf"] = False
        for _, r in rh[rh.rhythm.isin(VF_NOTES)].iterrows():
            t.loc[(t.start < r.end_s) & (t.start + WIN_S > r.start_s), "vf"] = True
        t["record"], t["source"] = n, db
        out.append(t)
        print(f"[{db} {i}/{len(names)}] {n}: {len(t)} windows", flush=True)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["start", "sharpness", "beat_corr", "vf", "record", "source"])


def judge(ecg: dict, noise: pd.DataFrame) -> None:
    """``ecg``: set name -> windows. Prints every candidate rule with a PASS / FAIL."""
    tune = ecg["ds1"][~ecg["ds1"].vf.astype(bool)]
    rules = choose(tune, noise[(noise.part == "tune") & (noise.source != "bw")])
    test_noise = noise[noise.part == "test"]
    for label, rule in rules.items():
        limits = ", ".join(f"{n} < {v:.2f}" for n, v in zip(("kurtosis", "correlation"), rule) if v is not None)
        print(f"\nRule '{label}': no ECG when {limits}")
        ok, complete = True, True
        for name, t in ecg.items():
            real = t[~t.vf.astype(bool)]
            if not len(real):
                print(f"  {name}: no data")
                complete = complete and name == "ds1"
                continue
            loss = flags(real, rule).mean()
            note = " (tuning)" if name == "ds1" else ""
            print(f"  {name}: real ECG wrongly flagged {loss:.2%} of {len(real)} windows{note}")
            if name != "ds1" and loss > MAX_LOSS:
                ok = False
        vf = pd.concat([t[t.vf.astype(bool)] for t in ecg.values() if len(t)])
        if len(vf):
            print(f"  ventricular flutter/fibrillation: {flags(vf, rule).mean():.0%} of {len(vf)} windows flagged")
        for name in ("em", "ma", "synthetic", "bw"):
            g = test_noise[test_noise.source == name]
            if not len(g):
                complete = complete and name not in NOISE_MUST_CATCH
                continue
            caught = flags(g, rule).mean()
            print(f"  noise {name}: caught {caught:.0%} of {len(g)} windows")
            if name in NOISE_MUST_CATCH and caught < MIN_CAUGHT:
                ok = False
        print("  RESULT:", "FAIL" if not ok else "PASS" if complete else "INCOMPLETE (data missing)")


def selftest() -> int:
    """A made-up ECG and made-up noise must be told apart, else the script itself is broken."""
    t = np.arange(int(300 * FS)) / FS
    phase = t % 0.8
    ecg = (np.exp(-((phase - 0.3) / 0.012) ** 2) + 0.2 * np.exp(-((phase - 0.55) / 0.05) ** 2)
           + np.random.default_rng(1).normal(0, 0.01, len(t)))
    a, b = window_table(ecg), window_table(synthetic_noise(300))
    print(f"made-up ECG: kurtosis {a.sharpness.median():.1f}, correlation {a['beat_corr'].median():.2f}, {len(a)} windows")
    print(f"noise:       kurtosis {b.sharpness.median():.1f}, correlation {b['beat_corr'].median():.2f}, {len(b)} windows")
    good = len(a) == 30 and len(b) == 30 and a.sharpness.min() > 8 and a["beat_corr"].min() > 0.9 and b.sharpness.max() < 5
    print("SELFTEST:", "OK" if good else "FAILED")
    return 0 if good else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["selftest", "download-noise", "eval"])
    ap.add_argument("--mitdb", default="data/raw/mitdb")
    ap.add_argument("--afdb", default="data/raw/afdb")
    ap.add_argument("--nsrdb", default="data/raw/nsrdb")
    ap.add_argument("--noise", default="data/raw/nstdb")
    ap.add_argument("--hours", type=float, default=6.0, help="first N hours of every AFDB / NSRDB record")
    a = ap.parse_args()
    if a.stage == "selftest":
        sys.exit(selftest())
    if a.stage == "download-noise":
        import wfdb
        wfdb.dl_database("nstdb", dl_dir=a.noise, records=["em", "ma", "bw"], annotators=None)
        print(f"Done: noise records in {a.noise}")
        return
    ecg = {"ds1": ecg_windows("ds1", a.mitdb, DS1, a.hours), "ds2": ecg_windows("ds2", a.mitdb, DS2, a.hours)}
    for db, path in (("afdb", a.afdb), ("nsrdb", a.nsrdb)):
        ecg[db] = ecg_windows(db, path, sorted(p.stem for p in Path(path).glob("*.hea")), a.hours)
    if not len(ecg["ds1"]):
        sys.exit(f"No DS1 records in {a.mitdb}: nothing to choose the thresholds from.")
    noise = noise_windows(a.noise)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([*ecg.values(), noise], ignore_index=True).to_csv(OUT / "windows.csv", index=False)
    judge(ecg, noise)
    print(f"\nSaved to {OUT / 'windows.csv'}")


if __name__ == "__main__":
    main()
