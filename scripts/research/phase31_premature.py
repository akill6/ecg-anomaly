"""Does a rule for premature beats (short RR interval) help to find S beats? App unchanged.

    python scripts/research/phase31_premature.py    # same inputs as phase30

A beat is premature if RR_prev < tau * median of the 10 RR intervals before it (only past beats),
it is not in a noisy stretch and, for the "regular" variant, those 10 intervals are regular (so
that atrial fibrillation does not set the rule off all the time). Alarm = detector OR premature.
tau and the variant (or no rule at all) are chosen on DS1: forest sensitivity at 10 false episodes
per hour. Methods are compared at the same number of false episodes per hour.

FIXED IN ADVANCE: the rule is accepted only if, for the Isolation Forest at 10 false episodes per
hour, sensitivity is higher on DS2 and on SVDB and not lower on LTDB.
Writes results/phase31.txt.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from phase29_metrics import beat_metrics, run
from phase30_equal_alarms import interval

from ecg_anomaly.data.mitbih import DS1, DS2, PACED
from ecg_anomaly.demo import fit_detector
from ecg_anomaly.demo.deep import load_deep
from ecg_anomaly.demo.store import load_detector
from ecg_anomaly.features import load_dataset
from ecg_anomaly.features.dataset import list_records
from ecg_anomaly.stream.episodes import episode_metrics, episode_sweep, threshold_grid

BASE = ("forest", "autoencoder")
TAUS = (0.70, 0.75, 0.80, 0.85)
VARIANTS = ("any rhythm", "regular")
RATE = 10.0
HISTORY = 10
SHOWN = ("sensitivity", "precision", "f1", "recall_S", "recall_V", "recall_F",
         "episode_sensitivity", "false_episodes_per_hour")


def rhythm(table):
    """Per beat: RR_prev / median of the earlier RR intervals, and how irregular those are."""
    g = table.groupby("record", sort=False)["time_s"]
    rr = g.diff()
    past = rr.groupby(table["record"], sort=False).shift(1)
    roll = past.groupby(table["record"], sort=False).rolling(HISTORY, min_periods=HISTORY)
    med = roll.median().reset_index(level=0, drop=True).sort_index()
    mad = roll.apply(lambda v: np.median(np.abs(v - np.median(v))), raw=True)
    mad = mad.reset_index(level=0, drop=True).sort_index()
    return (rr / med).to_numpy(), (mad / med).to_numpy()


def premature(table, tau, variant):
    ratio, spread = rhythm(table)
    hit = (ratio < tau) & ~table["noisy"].to_numpy(bool)
    return hit & (spread < 0.1) if variant == "regular" else hit


def with_rule(table, method, hit):
    """A score in which premature beats stand above every other beat."""
    score = table[method].to_numpy()
    return np.where(hit, score.max() + 1.0, score)


def at_rate(table, durations, column, rate):
    """Metrics at the most sensitive threshold within ``rate`` false episodes per hour. Going down
    from "no alarm", it stops at the first threshold over the rate (at very low thresholds episodes
    merge and the count falls again). The top value without the rule is tried too: rule alone."""
    score = table[column].to_numpy()
    grid = np.r_[score.max(), score[score < score.max()].max(), threshold_grid(table, score, 300)]
    sweep = episode_sweep(table, score, durations, np.unique(grid))
    sweep = sweep.sort_values("thr", ascending=False).reset_index(drop=True)
    within = (sweep["false_episodes_per_hour"] <= rate).cummin()
    thr = float(sweep[within]["thr"].iloc[-1])
    ep = episode_metrics(table, score, thr, durations)
    alarm = score > thr
    return {**beat_metrics(table.cls.to_numpy(), alarm), "episode_sensitivity": ep["sens_episode"],
            "false_episodes_per_hour": ep["false_episodes_per_hour"]}, alarm


def both_scores(forest, deep, folder, names, hours=None):
    tables, _, durations, _ = run({"forest": forest, "autoencoder": deep}, folder, names, hours)
    f, a = tables["forest"], tables["autoencoder"]
    assert len(f) == len(a) and np.allclose(f.time_s, a.time_s) and (f.record == a.record).all()
    out = f[["record", "time_s", "cls", "noisy"]].copy()
    out["forest"], out["autoencoder"] = f.score.to_numpy(), a.score.to_numpy()
    return out, durations["forest"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--features", default="data/processed")
    ap.add_argument("--models", default="models")
    ap.add_argument("--ltdb-hours", type=float, default=4.0)
    a = ap.parse_args()
    raw, models = Path(a.raw), Path(a.models)
    forest = load_detector(models / "detector_dct.pkl")
    deep = load_deep(models / "detector_deep.npz")

    print("DS1 (choosing the rule)", flush=True)
    table, _, durations = load_dataset(a.features)
    dev = table[table.split.isin(["train", "val"])].reset_index(drop=True)
    names = [r for r in DS1 if r not in PACED]
    parts, ds1_dur = [], {}
    for held in np.array_split(np.random.default_rng(0).permutation(names), 4):
        det = fit_detector(dev[~dev.record.isin(held)], durations, "dct", oof=False)
        t, d = both_scores(det, deep, raw / "mitdb", list(held))
        parts.append(t)
        ds1_dur.update(d)
    ds1 = pd.concat(parts, ignore_index=True)
    choices = {"no rule": at_rate(ds1, ds1_dur, "forest", RATE)[0]["sensitivity"]}
    for tau in TAUS:
        for v in VARIANTS:
            t = ds1.assign(x=with_rule(ds1, "forest", premature(ds1, tau, v)))
            choices[(tau, v)] = at_rate(t, ds1_dur, "x", RATE)[0]["sensitivity"]
    best = max(choices, key=choices.get)
    lines = ["DS1 forest sensitivity at 10 false episodes/h:"]
    lines += [f"  {k}: {v:.3f}" for k, v in choices.items()]
    lines += [f"chosen on DS1: {best}", ""]
    if best == "no rule":
        lines.append("The rule does not help on DS1: rejected, the test sets were not looked at.")
    else:
        passed = {}
        for title, folder, records, hours in (
                ("DS2", "mitdb", [r for r in DS2 if r not in PACED], None),
                ("SVDB", "svdb", None, None), ("LTDB", "ltdb", None, a.ltdb_hours)):
            if not ((raw / folder).is_dir() and list_records(raw / folder)):
                lines.append(f"{title}: no data/raw/{folder}, skipped\n")
                continue
            print(title, flush=True)
            t, dur = both_scores(forest, deep, raw / folder, records or list_records(raw / folder), hours)
            hit = premature(t, *best)
            cols = []
            for m in BASE:
                t[m + "+rule"] = with_rule(t, m, hit)
                cols += [m, m + "+rule"]
            got = {c: at_rate(t, dur, c, RATE) for c in cols}
            lines.append(f"{title} ({t.record.nunique()} records), at most {RATE:g} false episodes/h")
            lines.append(" " * 28 + "".join(f"{c:>18s}" for c in cols))
            for k in SHOWN:
                lines.append(f"  {k:26s}" + "".join(f"{got[c][0][k]:18.3f}" for c in cols))
            alarms = {c: got[c][1] for c in cols}
            alone = episode_metrics(t, hit.astype(float), 0.5, dur)["false_episodes_per_hour"]
            lines.append(f"  the rule alone gives {alone:.1f} false episodes/h"
                         + (f" (above {RATE:g}: then '+rule' cannot raise any alarm and shows 0)"
                            if alone > RATE else ""))
            for m in BASE:
                lo, hi = interval(t, alarms, m + "+rule", m, 2000)
                lines.append(f"  sensitivity gain of the rule, {m}, 95 %: [{lo:+.3f}, {hi:+.3f}]")
            lines.append("")
            gain = got["forest+rule"][0]["sensitivity"] - got["forest"][0]["sensitivity"]
            passed[title] = gain >= 0 if title == "LTDB" else gain > 0
        ok = len(passed) == 3 and all(passed.values())
        lines.append(f"VERDICT by the rule fixed in advance: {'ACCEPTED' if ok else 'NOT ACCEPTED'} {passed}")

    Path("results").mkdir(exist_ok=True)
    text = "\n".join(lines)
    Path("results/phase31.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
