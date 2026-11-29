"""ECG Anomaly Search: the app for readers (doctors, researchers).

    pip install -e ".[demo]"
    python scripts/build_detector.py --features data/processed --out models     # once, 1-2 min per method
    streamlit run scripts/app.py

Upload a one-column CSV / npy ECG; the app marks where to look (clusters of atypical beats,
irregular rhythm), shows the ECG around each finding, lets the reader confirm or dismiss it and
writes a PDF report. Everything runs locally. Research tool, not a medical device.

Environment: ECG_MODELS (folder with detector_<method>.pkl, default ``models``), ECG_DEMO_DIR
(optional PhysioNet folder for the demo record, default ``data/raw/mitdb``), ECG_PRELOAD (optional
path of a CSV/npy opened at start; used by the automated tests, where a file cannot be uploaded).
"""

import hashlib
import os
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ecg_anomaly.demo import analyze, plot_alarms, plot_overview, summarize  # noqa: E402
from ecg_anomaly.demo.io import parse_signal  # noqa: E402
from ecg_anomaly.demo.report import DISCLAIMER, STATUS, build_report_pdf  # noqa: E402
from ecg_anomaly.demo.store import load_detector  # noqa: E402
from ecg_anomaly.demo.summary import clock  # noqa: E402

MODELS = Path(os.environ.get("ECG_MODELS", "models"))
DEMO_DIR = Path(os.environ.get("ECG_DEMO_DIR", "data/raw/mitdb"))
DEMO_RECORD = "119"
METHODS = {"dct": "DCT (default)", "dft": "DFT", "haar": "DWT Haar", "db2": "DWT db2"}

st.set_page_config(page_title="ECG Anomaly Search", layout="wide")
st.markdown("""
<style>
.banner{border:1px solid #dfe3ea;border-left:6px solid var(--c);border-radius:12px;padding:14px 18px;margin-bottom:8px}
.banner h3{margin:0 0 4px 0;color:var(--t)}
.banner ul{margin:4px 0 0 0;padding-left:20px}
.banner li.n{color:#6b7385;font-size:0.92rem}
.note{font-size:0.85rem;color:#5b6475}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the detector ...")
def get_detector(method: str):
    return load_detector(MODELS / f"detector_{method}.pkl")


@st.cache_data(show_spinner="Analysing the recording ...", max_entries=3)
def run(key: str, _signal, fs: float, method: str, target: float):
    res = analyze(get_detector(method), _signal, fs, target_per_hour=target)
    return res, summarize(res)


def signal_key(sig: np.ndarray, fs: float) -> str:
    return hashlib.md5(np.ascontiguousarray(sig, dtype="float32").tobytes()).hexdigest()[:16] + f"_{fs:g}"


# ---------------------------------------------------------------- sidebar: recording and settings
signal, name, fs = None, "", 250.0
with st.sidebar:
    st.header("Recording")
    up = st.file_uploader("One-column CSV, TXT or .npy", type=["csv", "txt", "npy"])
    if DEMO_DIR.exists() and (DEMO_DIR / f"{DEMO_RECORD}.hea").exists():
        if st.button(f"Use the demo record (MIT-BIH {DEMO_RECORD})"):
            st.session_state["demo"] = True
    with st.expander("Advanced settings"):
        fs = st.number_input("Sampling rate, Hz", 50.0, 2000.0, 250.0, step=10.0)
        method = st.selectbox("Method", list(METHODS), format_func=METHODS.get)
        target = st.slider("Sensitivity: false alarms per hour", 1, 60, 10)
        st.caption("The defaults are the ones used in the evaluation. On a new recording the real "
                   "number of false alarms is typically 0.7 to 1.3 times the chosen one.")
    st.caption("Everything runs on this computer. The recording is not uploaded anywhere.")

if not (MODELS / f"detector_{method}.pkl").exists():
    st.error(f"No detector file for the method {method}: run "
             f"`python scripts/build_detector.py --transform {method} --out {MODELS}` once.")
    st.stop()

if up is not None:
    st.session_state["demo"] = False
    try:
        table = parse_signal(up.name, up.getvalue())
    except ValueError as e:
        st.error(f"Cannot read {up.name}: {e}")
        st.stop()
    col = table.columns[0]
    if table.shape[1] > 1:
        with st.sidebar:
            col = st.selectbox("Column with the ECG", list(table.columns))
    signal, name = table[col].to_numpy(dtype=float), Path(up.name).stem
elif os.environ.get("ECG_PRELOAD") and not st.session_state.get("demo"):
    _p = Path(os.environ["ECG_PRELOAD"])
    _t = parse_signal(_p.name, _p.read_bytes())
    signal, name = _t[_t.columns[0]].to_numpy(dtype=float), _p.stem
elif st.session_state.get("demo"):
    from ecg_anomaly.data import load_record
    rec = load_record(DEMO_RECORD, str(DEMO_DIR), target_fs=250.0)
    signal, fs, name = rec.signal[: int(30 * 60 * rec.fs)], rec.fs, f"MIT-BIH {DEMO_RECORD} (first 30 min)"

# ---------------------------------------------------------------- start screen
st.title("ECG Anomaly Search")
st.caption("Label-free search for atypical beats and irregular rhythm in long ECG recordings. "
           "Research tool, not a medical device.")
if signal is None:
    st.subheader("Find atypical beats in a long ECG, without any labels")
    st.write("Upload a recording in the left panel. The program marks where to look: clusters of "
             "atypical beats and stretches of irregular rhythm. Hours of ECG take about a minute.")
    a, b, c = st.columns(3)
    a.markdown("**1. Add a recording**\n\nSet the sampling rate under Advanced settings if it is not 250 Hz.")
    b.markdown("**2. Read the verdict**\n\nA short summary says whether a review is recommended and why.")
    c.markdown("**3. Review the findings**\n\nSee the ECG around each finding, confirm or dismiss it, download a PDF report.")
    st.info(DISCLAIMER)
    st.stop()

if len(signal) < fs * 20:
    st.error("The recording is shorter than 20 seconds: too short to analyse.")
    st.stop()

key = signal_key(signal, fs) + f"_{method}_{target}"
res, summ = run(key, signal, fs, method, float(target))
if st.session_state.get("key") != key:                       # new recording or new settings
    st.session_state.update(key=key, sel=1, status={}, report=None)
status: dict = st.session_state["status"]
dur = len(signal) / fs

# ---------------------------------------------------------------- verdict banner
s = summ.stats
review = summ.level == "review"
color, tone = ("#d97a0b", "#8a4a07") if review else ("#2f7d54", "#1f6b43")
title = "Review recommended" if review else "No notable findings"
items = "".join(f'<li class="n">{r}</li>' if r.startswith("Note:") else f"<li>{r}</li>" for r in summ.reasons)
st.markdown(f'<div class="banner" style="--c:{color};--t:{tone}"><h3>{title}</h3><ul>{items}</ul></div>',
            unsafe_allow_html=True)
hr = "" if s["hr_median"] != s["hr_median"] else f" · heart rate median {s['hr_median']:.0f} bpm"
settings = f"Method: {METHODS[method]} · Sensitivity: {target} false alarms/h · Sampling rate: {fs:g} Hz"
st.caption(f"{name} · {clock(dur)} · {s['beats']:,} beats · {s['episodes']} alarm episodes{hr}")
st.markdown(f'<p class="note"><b>Settings used:</b> {settings}</p>', unsafe_allow_html=True)
st.markdown('<p class="note">Findings are hints for a specialist, not a diagnosis. The method learns '
            "without labels and misses many supraventricular beats: “nothing found” does not mean "
            "“healthy”. Irregular rhythm is not always atrial fibrillation: frequent premature beats "
            "also cause it. The verdict rule was checked on a limited number of public recordings: it can "
            "miss findings or flag normal ones.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------- findings and viewer
n_f = len(summ.findings)


def select(n: int) -> None:
    st.session_state["sel"] = n


def mark(n: int, value: str) -> None:
    status[n] = value


left, right = st.columns([1, 2.2])
with left:
    reviewed = sum(1 for v in status.values() if v)
    st.subheader("What to review")
    st.caption(f"{reviewed} of {n_f} reviewed" if n_f else "no findings")
    for f in summ.findings:
        when = clock(f.start) if f.kind == "atypical" else f"{clock(f.start)} to {clock(f.end)}"
        mark_txt = {"confirmed": "✔ confirmed", "dismissed": "not relevant"}.get(status.get(f.n), "to review")
        st.button(f"{f.n}. {when} · {f.label} · {mark_txt}", key=f"find{f.n}",
                  on_click=select, args=(f.n,),
                  type="primary" if st.session_state["sel"] == f.n else "secondary")
        st.caption(f.text)
    if n_f:
        st.caption("Sorted by strength; the strongest finding of each kind comes first. "
                   "All alarm episodes are in the table below.")

with right:
    sel = st.session_state["sel"] if n_f else 0
    cur = summ.findings[sel - 1] if n_f and 1 <= sel <= n_f else None
    window = st.radio("Window", [10, 30, 60], index=1, horizontal=True, format_func=lambda v: f"{v} s")
    if cur is not None:
        st.subheader(f"Finding {cur.n}: {cur.label} at {clock(cur.start)}")
        st.caption(cur.text)
        c1, c2, c3, c4 = st.columns(4)
        c1.button("Confirm", key="confirm", on_click=mark, args=(cur.n, "confirmed"))
        c2.button("Not relevant", key="dismiss", on_click=mark, args=(cur.n, "dismissed"))
        c3.button("‹ Previous", key="prev", on_click=select, args=((sel - 2) % n_f + 1,))
        c4.button("Next ›", key="next", on_click=select, args=(sel % n_f + 1,))
        centre = (cur.start + cur.end) / 2 if cur.kind == "atypical" else cur.start + window / 2
        st.caption(f"Status: {STATUS[status.get(cur.n)]}")
    else:
        st.subheader("ECG")
        centre = window / 2
    start_default = float(min(max(centre - window / 2, 0.0), max(dur - window, 0.0)))
    start = st.slider("Window start, s", 0.0, float(max(dur - window, 1.0)), start_default, 1.0,
                      key=f"pos_{key}_{sel}_{window}")
    fig = plot_alarms(signal, fs, res, start, float(window))
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Whole recording")
st.caption("Bars: alarm episodes per time bin (grey: in a noisy stretch). Blue strip: irregular rhythm.")
fig = plot_overview(res, dur)
st.pyplot(fig)
plt.close(fig)

# ---------------------------------------------------------------- table and report
with st.expander(f"All alarm episodes ({len(res.episodes)})"):
    ep = res.episodes.copy()
    ep.insert(0, "time", ep["start"].map(clock))
    st.dataframe(ep.round(2), hide_index=True)
    st.download_button("Download episodes (CSV)", res.episodes.to_csv(index=False),
                       f"{name}_episodes.csv", "text/csv")

st.subheader("Report")
if st.button("Prepare PDF report"):
    with st.spinner("Writing the report ..."):
        st.session_state["report"] = build_report_pdf(res, signal, fs, summ, name, status, settings=settings)
if st.session_state.get("report"):
    st.download_button("Download the PDF report", st.session_state["report"],
                       f"{name}_report.pdf", "application/pdf")
    st.caption("The report contains the review marks set so far. Prepare it again after changing them.")
st.markdown(f'<p class="note">{DISCLAIMER}</p>', unsafe_allow_html=True)
