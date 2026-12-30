"""What the web page shows: the same verdict, findings and pictures as the Streamlit app.

The server keeps nothing between requests, so the page sends the recording again when it needs a
picture it does not have yet (another window, another finding)."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..demo import plot_alarms, plot_overview
from ..demo.deep import expected_beats
from ..demo.plot import plot_expected
from ..demo.summary import clock, verdict_title

WINDOWS = (10, 30, 60)
PREPARED_LIMIT = 2_800_000      # characters of pictures prepared in advance (hosting caps a reply at 4.5 MB)
RESEARCH = ("Research mode: autoencoders trained on healthy people. In the evaluation it was weaker than "
            "the main detector (lower AUROC on all four test sets), and the verdict rule was not checked "
            "with it. Use the Isolation Forest to decide what to review.")
HINTS = ("Findings are hints for a specialist, not a diagnosis. Not every alarm episode is an arrhythmia: "
         "on four test databases there were 1 to 28 false alarm episodes per hour. The method learns "
         "without labels and misses many supraventricular beats: “nothing found” does not mean “healthy”. "
         "Irregular rhythm is not always atrial fibrillation: frequent premature beats also cause it. The "
         "verdict rule was checked on a limited number of public recordings: it can miss findings or flag "
         "normal ones.")


def demo_dir() -> Path:
    return Path(os.environ.get("ECG_DEMO_DATA", "demo_data"))


def demo_index() -> dict:
    f = demo_dir() / "index.json"
    return {d["id"]: d for d in json.loads(f.read_text())} if f.exists() else {}


def load_demo(demo_id: str):
    """(signal, sampling rate, entry) of a demo recording that ships with the program."""
    d = demo_index()[demo_id]
    return np.load(demo_dir() / d["file"]).astype(float), float(d["fs"]), d


def demo_source(d: dict) -> str:
    return f"{d['source']}, PhysioNet, ODC-By 1.0 (excerpt, one channel)"


def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def label(name: str, method: str) -> str:
    return "Autoencoder (research)" if name == "deep" else f"Isolation Forest, {method.upper()}"


def centre_of(finding, window: float) -> float:
    if finding is None:
        return window / 2
    return (finding.start + finding.end) / 2 if finding.kind == "atypical" else finding.start + window / 2


def window_view(signal, fs, runs, main, finding, window, start, method, deep):
    """The pictures of one window: the main chart and, depending on the mode, the comparison and
    what the autoencoder expected."""
    dur = len(signal) / fs
    if start is None:
        start = centre_of(finding, window) - window / 2
    start = float(min(max(start, 0.0), max(dur - window, 0.0)))
    out = {"start": round(start, 2), "main": png(plot_alarms(signal, fs, runs[main][0], start, float(window))),
           "compare": [], "expected": None}
    if len(runs) > 1:
        for name in ("forest", "deep"):
            out["compare"].append({"title": label(name, method),
                                   "png": png(plot_alarms(signal, fs, runs[name][0], start, float(window)))})
    if "deep" in runs:
        curves = expected_beats(deep, signal, fs, runs["deep"][0].table, start, float(window))
        out["expected"] = png(plot_expected(*curves))
    return out


def size(view: dict) -> int:
    return len(view["main"]) + len(view["expected"] or "") + sum(len(c["png"]) for c in view["compare"])


def build(signal, fs, runs, main, method, window, deep):
    """Everything the page shows for one recording. ``runs`` = {name: (Analysis, Summary)}."""
    res, summ = runs[main]
    dur = len(signal) / fs
    s = summ.stats
    hr = "" if s["hr_median"] != s["hr_median"] else f" · heart rate median {s['hr_median']:.0f} bpm"
    findings = [{"n": f.n, "label": f.label, "text": f.text, "at": clock(f.start),
                 "when": clock(f.start) if f.kind == "atypical" else f"{clock(f.start)}–{clock(f.end)}"}
                for f in summ.findings]

    views, used = {}, 0
    for f in summ.findings or [None]:
        view = window_view(signal, fs, runs, main, f, window, None, method, deep)
        views[str(f.n if f else 0)] = view
        used += size(view)
        if used + size(view) > PREPARED_LIMIT:          # the page asks for the rest when needed
            break

    overviews = [{"title": label(n, method), "png": png(plot_overview(runs[n][0], dur))}
                 for n in ("forest", "deep") if n in runs]
    compare = None
    if len(runs) > 1:
        rows = [{"detector": label(n, method), "alarmed beats": int(r.table["alarm"].sum()),
                 "alarm episodes": len(r.episodes), "episodes per hour": round(r.episodes_per_hour, 1),
                 "verdict": verdict_title(sm.level, bool(r.skipped))}
                for n in ("forest", "deep") for r, sm in [runs[n]]]
        a, b = (set(runs[n][0].table.loc[runs[n][0].table["alarm"], "sample"]) for n in ("forest", "deep"))
        compare = {"rows": rows,
                   "beats": f"Beats alarmed by both: {len(a & b)} · only by the Isolation Forest: {len(a - b)} "
                            f"· only by the autoencoder: {len(b - a)}. Without a specialist's labels this "
                            "shows where they differ, not which one is right."}
    episodes = res.episodes.head(1000).copy()
    episodes.insert(0, "time", episodes["start"].map(clock))
    return {
        "verdict": {"level": summ.level, "title": verdict_title(summ.level, bool(res.skipped)),
                    "reasons": sorted(summ.reasons, key=lambda r: r.startswith("Note:"))},
        "summary_line": f"{clock(dur)} · {s['beats']:,} beats · {s['episodes']} alarm episodes "
                        f"({res.episodes_per_hour:.1f} per hour){hr}",
        "duration_s": round(dur, 2),
        "research": RESEARCH if main == "deep" else None,
        "hints": HINTS,
        "findings": findings,
        "views": views,
        "overviews": overviews,
        "compare": compare,
        "skipped": bool(res.skipped),
        "episodes_total": len(res.episodes),
        "episodes": json.loads(episodes.round(2).to_json(orient="records")),
    }
