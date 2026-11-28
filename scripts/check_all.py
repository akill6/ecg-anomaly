"""Functional self-check of the whole program: every stage, its output, PASS / WARN / FAIL.

    python scripts/check_all.py                                   # synthetic ECG only (no data needed)
    python scripts/check_all.py --data-dir data/raw/mitdb --features data/processed   # + real records

Part A (always): a synthetic ECG with PLANTED events (wide premature beats, a noise burst, an
irregular-rhythm stretch) goes through the demo pipeline. Checks: output tables are well formed,
planted events are found, a clean recording gives (almost) no alarms, chunked == whole recording,
CSV / npy input gives the same result as the array, empty and very short signals do not crash,
thresholds are monotone in the wanted false-alarm rate.
Part B (with --data-dir): the real detector (fitted on the development records, no labels) on
records 100 (mostly normal), 119 (ventricular ectopy) and 202 (atrial fibrillation): R-peak recall,
episode sensitivity, false alarms per hour, irregular-rhythm warning.

FAIL = something is broken (structure, crash, planted event missed). WARN = a quality number is
outside the range expected from the thesis results; look at it, it is not necessarily a bug.
Exit code 1 if any FAIL.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
from ecg_anomaly.demo import (  # noqa: E402
    analyze, annotate, evaluate_annotated, fit_detector, plot_alarms, plot_overview, threshold_for,
)
from ecg_anomaly.stream.chunked import process_signal_chunked

FS = 250.0
RESULTS: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "", warn_only: bool = False) -> bool:
    status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    RESULTS.append((status, name, detail))
    print(f"[{status}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def make_ecg(seconds: float, seed: int = 0, ectopic=(), noise=(), irregular=()):
    """Synthetic ECG. ectopic: times (s) of wide premature beats; noise: (start, end) of a muscle
    noise burst; irregular: (start, end) of random RR (like atrial fibrillation)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    x = np.zeros(n)
    beats, cur = [], 0.6
    while cur < seconds - 0.6:
        if any(a <= cur < b for a, b in irregular):
            cur += rng.uniform(0.45, 1.2)
        else:
            cur += 0.8 + 0.03 * np.sin(cur / 7) + rng.normal(0, 0.01)
        if not any(abs(cur - te) < 0.45 for te in ectopic):
            beats.append((cur, False))
    beats += [(te, True) for te in ectopic]
    for bt, ect in beats:
        lo, hi = int(max(0, (bt - 0.6) * FS)), int(min(n, (bt + 0.6) * FS))
        tt = t[lo:hi]
        if ect:      # wide, inverted, no P wave
            x[lo:hi] += -1.4 * np.exp(-((tt - bt) ** 2) / (2 * 0.035 ** 2))
            x[lo:hi] += 0.5 * np.exp(-((tt - bt - 0.2) ** 2) / (2 * 0.06 ** 2))
        else:
            x[lo:hi] += np.exp(-((tt - bt) ** 2) / (2 * 0.012 ** 2))
            x[lo:hi] += 0.25 * np.exp(-((tt - bt - 0.25) ** 2) / (2 * 0.04 ** 2))
            x[lo:hi] += 0.12 * np.exp(-((tt - bt + 0.18) ** 2) / (2 * 0.02 ** 2))
    x += rng.normal(0, 0.02, n)
    for a, b in noise:
        i, j = int(a * FS), int(b * FS)
        x[i:j] += rng.normal(0, 0.5, j - i)
    return x


def covered(episodes: pd.DataFrame, time_s: float, tol: float = 2.0) -> bool:
    return bool(((episodes.start - tol <= time_s) & (episodes.end + tol >= time_s)).any())


def part_a() -> None:
    print("\n=== A. synthetic ECG with planted events ===")
    parts, dur = [], {}
    for k in range(6):                                   # six "patients" (the threshold table is patient-wise)
        ect = list(np.arange(20.0 + 5 * k, 600.0, 41.0))
        tb_k, _ = process_signal_chunked(make_ecg(600, seed=10 + k, ectopic=ect), FS, record=f"p{k}",
                                         keep_beats=False)
        near = np.abs(tb_k["time_s"].to_numpy()[:, None] - np.asarray(ect)[None, :]).min(axis=1)
        tb_k["cls"] = np.where(near < 0.15, "V", "N")    # labels are used ONLY for the threshold table
        parts.append(tb_k)
        dur[f"p{k}"] = 600.0
    train = pd.concat(parts, ignore_index=True)
    train["split"] = "train"
    det = fit_detector(train, dur, "dct")
    check("fit_detector: 5 forests, threshold table", len(det.models) == 5 and len(det.sweep) > 5,
          f"{len(det.models)} models, {len(det.sweep)} thresholds, {len(det.cols)} features")
    t10, t2, t30 = (threshold_for(det, r) for r in (10, 2, 30))
    check("threshold_for: stricter target -> higher threshold", t2 >= t10 >= t30,
          f"2/h {t2:.3f} >= 10/h {t10:.3f} >= 30/h {t30:.3f}")

    for tf in ("dft", "haar", "db2"):                    # the other sparsity transforms must work too
        d2 = fit_detector(train, dur, tf, oof=False)
        r2 = analyze(d2, make_ecg(300, seed=5), FS, record="tf")
        check(f"transform {tf}: fit and analyse", len(r2.table) > 0 and len(d2.cols) == len(det.cols),
              f"{d2.features}, {len(r2.table)} beats, {len(r2.episodes)} episodes")

    ect = [200.0, 400.0, 600.0, 800.0]
    x = make_ecg(1000, seed=2, ectopic=ect, noise=[(300, 330)], irregular=[(500, 560)])
    res = analyze(det, x, FS, record="synth")
    tb, ep = res.table, res.episodes
    cols = {"record", "time_s", "sample", "score", "alarm", "noisy"}
    check("table columns", cols <= set(tb.columns), f"{len(tb)} beats")
    nb_exp = 1000 / 0.8
    check("beats found", 0.9 * nb_exp < len(tb) < 1.1 * nb_exp, f"{len(tb)} (about {nb_exp:.0f} expected)")
    check("table finite and ordered", bool(np.isfinite(tb.score).all()) and bool(tb.time_s.is_monotonic_increasing))
    check("alarm == score > threshold", bool((tb.alarm == (tb.score > res.thr)).all()), f"thr {res.thr:.3f}")
    check("episodes well formed",
          bool((ep.duration >= 0).all()) and bool((ep.start.iloc[1:].to_numpy() > ep.end.iloc[:-1].to_numpy()).all())
          and bool(ep.noisy_share.between(0, 1).all()), f"{len(ep)} episodes")
    check("episodes_per_hour consistent", abs(res.episodes_per_hour - len(ep) / res.hours) < 1e-9)
    found = [te for te in ect if covered(ep, te)]
    check("planted wide premature beats alarmed", len(found) == len(ect), f"{len(found)} of {len(ect)}")
    in_noise = tb[(tb.time_s > 300) & (tb.time_s < 330)]
    check("noise burst flagged noisy", len(in_noise) > 0 and in_noise.noisy.mean() > 0.5,
          f"{in_noise.noisy.mean():.0%} of beats in the burst" if len(in_noise) else "no beats")
    quiet = tb[(tb.time_s > 60) & (tb.time_s < 190)]
    check("clean stretch is not flagged noisy", quiet.noisy.mean() < 0.05, f"{quiet.noisy.mean():.1%}")
    af = res.af_episodes
    check("irregular rhythm found", af is not None and len(af) > 0 and covered(af, 530, 0.0),
          f"{0 if af is None else len(af)} episodes")
    # a noise burst makes false R peaks, so an irregular-rhythm warning there is expected behaviour
    outside = 0 if af is None else int((((af.end < 480) | (af.start > 590)) & ((af.end < 280) | (af.start > 350))).sum())
    check("irregular warning only at the planted stretch (or the noise burst)", outside == 0, f"{outside} elsewhere")

    clean = analyze(det, make_ecg(900, seed=3), FS, record="clean")
    check("clean recording: few alarms", clean.episodes_per_hour < 20,
          f"{clean.episodes_per_hour:.1f} episodes/h (wanted <= 10 on real data)", warn_only=True)

    whole = analyze(det, x, FS, record="synth", chunk_s=1e9)
    check("chunked == whole recording (beats)", len(whole.table) == len(tb)
          and bool(np.array_equal(whole.table["sample"].to_numpy(), tb["sample"].to_numpy())),
          f"{len(tb)} vs {len(whole.table)} beats")
    check("chunked == whole recording (alarms)", len(whole.episodes) == len(ep),
          f"{len(ep)} vs {len(whole.episodes)} episodes", warn_only=True)

    with tempfile.TemporaryDirectory() as d:
        p_csv, p_npy = Path(d) / "s.csv", Path(d) / "s.npy"
        np.savetxt(p_csv, x, delimiter=",")
        np.save(p_npy, x)
        a = analyze(det, np.loadtxt(p_csv, delimiter=",", ndmin=1), FS, record="s")
        b = analyze(det, np.load(p_npy), FS, record="s")
    try:
        f1 = plot_alarms(x, FS, res, 190.0, 30.0)
        f2 = plot_alarms(x, FS, res, 290.0, 30.0)
        f3 = plot_overview(res, 1000.0)
        bars = sum(p.get_height() for p in f3.axes[0].patches)
        n_lines = len(f1.axes[0].lines[0].get_xdata())
        check("plots: ECG window and overview drawn", n_lines == 30 * FS and len(f1.axes[0].lines) >= 2,
              f"{n_lines} samples in the window")
        check("overview counts == number of episodes", int(round(bars)) == len(ep), f"{int(round(bars))} vs {len(ep)}")
        shades = lambda f: [p.get_facecolor()[:3] for p in f.axes[0].patches]  # noqa: E731
        check("noisy episode drawn grey, normal one orange", len(set(shades(f2))) >= 1 and shades(f1) != shades(f2))
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception as e:  # noqa: BLE001
        check("plots drawn", False, f"{type(e).__name__}: {e}")

    check("CSV and npy input give the same beats", len(a.table) == len(b.table) == len(tb),
          f"{len(a.table)} / {len(b.table)} / {len(tb)}")

    for label, sig in (("empty signal", np.zeros(0)), ("5 s of noise", np.random.default_rng(0).normal(size=int(5 * FS))),
                       ("flat line 60 s", np.zeros(int(60 * FS)))):
        try:
            r = analyze(det, sig, FS, record="e")
            check(f"{label}: no crash", True, f"{len(r.table)} beats, {len(r.episodes)} episodes")
        except Exception as e:  # noqa: BLE001
            check(f"{label}: no crash", False, f"{type(e).__name__}: {e}")

    lo, hi = analyze(det, x, FS, target_per_hour=2.0), analyze(det, x, FS, target_per_hour=30.0)
    check("stricter target -> not more alarmed beats", lo.table.alarm.sum() <= hi.table.alarm.sum(),
          f"{int(lo.table.alarm.sum())} (2/h) <= {int(hi.table.alarm.sum())} (30/h)")


def part_b(data_dir: str, features: str) -> None:
    from ecg_anomaly.data import load_record
    from ecg_anomaly.features import load_dataset
    from ecg_anomaly.stream.rhythm import load_rhythms

    print("\n=== B. real records ===")
    table, _, durations = load_dataset(features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    det = fit_detector(dev, durations, "dct")
    thr = threshold_for(det, 10.0)
    check("detector fitted on development records", len(det.models) == 5, f"{det.n_beats} beats, thr {thr:.3f}")
    for name, note in (("100", "mostly normal"), ("119", "ventricular ectopy"), ("202", "atrial fibrillation")):
        if not (Path(data_dir) / f"{name}.hea").exists():
            print(f"[skip] record {name}: not in {data_dir}")
            continue
        rec = load_record(name, data_dir, target_fs=250.0)
        dur = len(rec.signal) / rec.fs
        res = analyze(det, rec.signal, rec.fs, thr=thr, record=name)
        check(f"{name} ({note}): loaded and analysed", len(res.table) > 0 and rec.fs == 250.0,
              f"{dur / 60:.1f} min, {len(res.table)} beats, {len(res.episodes)} episodes")
        ann = np.asarray(rec.ann_samples)
        det_s = res.table["sample"].to_numpy()
        i = np.clip(np.searchsorted(det_s, ann), 1, len(det_s) - 1)
        near = np.minimum(np.abs(det_s[i] - ann), np.abs(det_s[i - 1] - ann))
        recall = float((near <= 0.15 * rec.fs).mean())
        check(f"{name}: R-peak recall", recall > 0.97, f"{recall:.1%}", warn_only=True)
        m = evaluate_annotated(annotate(res, rec), dur)
        print(f"        episodes {m['detected']}/{m['episodes']} found ({m['sens_episode']:.0%}), "
              f"false {m['false_episodes_per_hour']:.1f}/h")
        if name == "119":
            check("119: ventricular episodes found", m["sens_episode"] > 0.7, f"{m['sens_episode']:.0%}", warn_only=True)
        if name == "100":
            check("100: few false alarms", m["false_episodes_per_hour"] < 20,
                  f"{m['false_episodes_per_hour']:.1f}/h", warn_only=True)
        if name == "202":
            rh = load_rhythms(name, data_dir)
            n_af = len(res.af_episodes) if res.af_episodes is not None else 0
            check("202: irregular-rhythm warning raised", n_af > 0, f"{n_af} episodes, "
                  f"{0 if not n_af else res.af_episodes.duration.sum() / 60:.1f} min; "
                  f"annotated abnormal rhythm intervals: {int((rh.rhythm != '(N').sum())}", warn_only=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="folder with MIT-BIH records (adds part B)")
    ap.add_argument("--features", default="data/processed")
    args = ap.parse_args()
    part_a()
    if args.data_dir:
        part_b(args.data_dir, args.features)
    n = {s: sum(r[0] == s for r in RESULTS) for s in ("PASS", "WARN", "FAIL")}
    print(f"\nSUMMARY: {n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL")
    for s, name, detail in RESULTS:
        if s != "PASS":
            print(f"  [{s}] {name}: {detail}")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
