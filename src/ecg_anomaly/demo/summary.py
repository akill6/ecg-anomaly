"""What a reader of the recording should look at: findings, quality, and a verdict.

Built only from the output of ``analyze`` (alarm episodes, irregular-rhythm intervals, noisy flag),
no new model. A *finding* is either a cluster of alarm episodes ("atypical beats") or an interval of
irregular rhythm. Findings are ranked by the strength of their own evidence and the two kinds are
interleaved, so the strongest of each kind comes first.

The verdict ("review" / "none") is a rule (see ``VerdictRule``) calibrated on MIT-BIH DS1 and checked on
LTDB, AFDB and NSRDB (``scripts/phase19_verdict.py``, ``scripts/phase20_irregular.py``). It is a hint for a
specialist, not a diagnosis; "none" does not mean healthy (the method misses many S beats).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VerdictRule:
    """Thresholds of the verdict. ``review`` if a cluster or the irregular rhythm exceeds its threshold."""
    cluster_gap_s: float = 30.0       # alarm episodes closer than this form one cluster
    cluster_beats: int = 5            # a cluster with at least this many alarmed beats is notable
    rate_per_hour: float = 20.0       # alarm episodes (not noisy) per hour above which a note is shown
    rate_decides: bool = False        # True: this rate alone also gives "review" (it fired on almost everything)
    irregular_share: float = 0.20     # share of the recording with irregular rhythm
    irregular_min_s: float = 30.0     # shorter irregular intervals are not listed
    noisy_share: float = 0.10         # share of noisy beats that is worth a warning


@dataclass
class Finding:
    n: int
    kind: str                         # "atypical" | "irregular"
    start: float                      # seconds
    end: float
    beats: int                        # alarmed beats (atypical) or 0
    peak_score: float
    text: str

    @property
    def label(self) -> str:
        return "Atypical beats" if self.kind == "atypical" else "Irregular rhythm"


@dataclass
class Summary:
    level: str                        # "review" | "none"
    reasons: list[str]
    findings: list[Finding]
    stats: dict = field(default_factory=dict)


def clock(sec: float) -> str:
    """m:ss, or h:mm:ss from one hour on."""
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def clusters(episodes: pd.DataFrame, gap_s: float) -> list[dict]:
    """Merge alarm episodes (sorted by start) whose gap is shorter than ``gap_s``."""
    out: list[dict] = []
    for _, e in episodes.sort_values("start").iterrows():
        if out and e.start - out[-1]["end"] < gap_s:
            c = out[-1]
            c["end"] = max(c["end"], float(e.end))
            c["beats"] += int(e.n_beats)
            c["peak"] = max(c["peak"], float(e.peak_score))
            c["episodes"] += 1
        else:
            out.append({"start": float(e.start), "end": float(e.end), "beats": int(e.n_beats),
                        "peak": float(e.peak_score), "episodes": 1})
    return out


def heart_rate(table: pd.DataFrame) -> dict:
    """Median heart rate and its 5-95 % range from the RR intervals (artefacts above 2 s or below
    0.3 s are left out). NaN when there are too few beats."""
    t = table["time_s"].to_numpy()
    rr = np.diff(t)
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    if len(rr) < 10:
        return {"hr_median": np.nan, "hr_low": np.nan, "hr_high": np.nan}
    hr = 60.0 / rr
    return {"hr_median": float(np.median(hr)), "hr_low": float(np.percentile(hr, 5)),
            "hr_high": float(np.percentile(hr, 95))}


def summarize(res, rule: VerdictRule = VerdictRule(), max_findings: int = 8) -> Summary:
    """Findings, statistics and the verdict of one ``Analysis``."""
    hours = res.hours
    dur = hours * 3600.0
    ep = res.episodes
    clean = ep[~ep.noisy] if len(ep) else ep
    tab = res.table
    noisy_share = float(tab["noisy"].mean()) if len(tab) and "noisy" in tab else 0.0

    atyp = []
    for c in clusters(clean, rule.cluster_gap_s) if len(clean) else []:
        if c["beats"] >= rule.cluster_beats:
            span = max(c["end"] - c["start"], 0.0)
            atyp.append(Finding(0, "atypical", c["start"], c["end"], c["beats"], c["peak"],
                                f"{c['beats']} atypical beats within {span:.0f} s"))
    atyp.sort(key=lambda f: (-f.beats, -f.peak_score))

    irr = []
    af = res.af_episodes
    irr_s = 0.0
    if af is not None and len(af):
        irr_s = float(af["duration"].sum())
        for _, a in af.iterrows():
            if a["duration"] >= rule.irregular_min_s:
                m = a["duration"] / 60.0
                txt = f"RR intervals irregular for {m:.1f} min" if m >= 1 else \
                    f"RR intervals irregular for {a['duration']:.0f} s"
                irr.append(Finding(0, "irregular", float(a.start), float(a.end), 0, 0.0, txt))
    irr.sort(key=lambda f: -(f.end - f.start))

    findings, i, j = [], 0, 0                  # strongest of each kind first, kinds alternate
    while (i < len(atyp) or j < len(irr)) and len(findings) < max_findings:
        if i < len(atyp):
            findings.append(atyp[i])
            i += 1
        if j < len(irr) and len(findings) < max_findings:
            findings.append(irr[j])
            j += 1
    for k, f in enumerate(findings, 1):
        f.n = k

    rate = len(clean) / hours if hours else 0.0
    irr_share = irr_s / dur if dur else 0.0
    top = max((c["beats"] for c in clusters(clean, rule.cluster_gap_s)), default=0) if len(clean) else 0
    reasons: list[str] = []
    if rule.rate_decides and rate > rule.rate_per_hour:
        reasons.append(f"Many alarm episodes: {len(clean)} ({rate:.0f} per hour)")
    if top >= rule.cluster_beats:
        best = atyp[0] if atyp else None
        where = f", strongest at {clock(best.start)}" if best else ""
        reasons.append(f"Clusters of atypical beats ({len(atyp)} found{where})")
    if irr_share >= rule.irregular_share:
        reasons.append(f"Irregular rhythm for {irr_s / 60:.0f} of {dur / 60:.0f} min ({irr_share:.0%})")
    level = "review" if reasons else "none"
    if not reasons:
        reasons.append("No clusters of atypical beats and no long irregular rhythm found")
    if not rule.rate_decides and rate > rule.rate_per_hour:      # information only, it does not change the verdict
        reasons.append(f"Note: {len(clean)} alarm episodes ({rate:.0f} per hour), not part of the verdict")
    if noisy_share >= rule.noisy_share:
        reasons.append(f"Noisy signal: {noisy_share:.0%} of beats are in noisy stretches, "
                       "alarms there are less reliable")
    else:
        reasons.append("Signal quality is good" if noisy_share < 0.02 else
                       f"Some noisy stretches ({noisy_share:.0%} of beats)")
    stats = {"duration_s": dur, "beats": int(len(tab)), "episodes": int(len(ep)),
             "episodes_clean": int(len(clean)), "rate_per_hour": rate, "irregular_s": irr_s,
             "irregular_share": irr_share, "noisy_share": noisy_share,
             "top_cluster_beats": int(top), **heart_rate(tab)}
    return Summary(level, reasons, findings, stats)
