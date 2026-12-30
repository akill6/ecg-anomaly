"""ECG Anomaly Search: the app for readers (doctors, researchers).

    pip install -e ".[demo]"
    python scripts/build_detector.py --features data/processed --out models     # once, 1-2 min per method
    streamlit run scripts/app.py

Upload a one-column CSV / npy ECG; the app marks where to look (clusters of atypical beats,
irregular rhythm), shows the ECG around each finding, lets the reader confirm or dismiss it and
writes a PDF report. Everything runs locally. Research tool, not a medical device.

Environment: ECG_MODELS (folder with detector_<method>.pkl, default ``models``), ECG_DEMO_DATA
(folder with the demo recordings, default ``demo_data``), ECG_PRELOAD (optional
path of a CSV/npy opened at start; used by the automated tests, where a file cannot be uploaded).
"""

import hashlib
import json
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ecg_anomaly.demo import analyze, plot_alarms, plot_overview, summarize  # noqa: E402
from ecg_anomaly.demo.deep import expected_beats, load_deep  # noqa: E402
from ecg_anomaly.demo.plot import plot_expected  # noqa: E402
from ecg_anomaly.demo.io import parse_signal, time_columns, time_rate  # noqa: E402
from ecg_anomaly.demo.report import DISCLAIMER, STATUS, build_report_pdf  # noqa: E402
from ecg_anomaly.demo.store import load_detector  # noqa: E402
from ecg_anomaly.demo.summary import clock, verdict_title  # noqa: E402
from ecg_anomaly.demo.upload_check import MAX_MB, check_length, check_upload  # noqa: E402

PUBLIC = os.environ.get("ECG_PUBLIC") == "1"      # set by public_app.py: a site open to everyone

MODELS = Path(os.environ.get("ECG_MODELS", "models"))
DEMO_DIR = Path(os.environ.get("ECG_DEMO_DATA", "demo_data"))      # made by scripts/make_demo_data.py
TARGET = 10.0     # fixed alarm threshold: false alarm episodes per hour on the development data
METHODS = {"dct": "DCT (default)", "dft": "DFT", "haar": "DWT Haar", "db2": "DWT db2"}
DEEP_FILE = MODELS / "detector_deep.npz"          # made by scripts/build_deep_detector.py
NAMES = {**METHODS, "deep": "Autoencoder (research)"}
MODES = {"forest": "Isolation Forest (main)", "deep": "Autoencoder (research mode)",
         "both": "Compare both"}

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
    if method == "deep":
        return load_deep(DEEP_FILE)
    return load_detector(MODELS / f"detector_{method}.pkl")


@st.cache_resource
def server_slot() -> threading.Semaphore:
    return threading.Semaphore(1)                  # shared by all visitors


@contextmanager
def one_at_a_time():
    """On the public site only one heavy job runs at a time, so memory does not run out."""
    if not PUBLIC:
        yield
        return
    if not server_slot().acquire(timeout=90):
        st.error("The server is busy with other visitors. Please try again in a minute.")
        st.stop()
    try:
        yield
    finally:
        server_slot().release()


def compute(_signal, fs: float, method: str, target: float):
    with one_at_a_time():
        res = analyze(get_detector(method), _signal, fs, target_per_hour=target)
        return res, summarize(res)


@st.cache_data(show_spinner="Analysing the recording ...", max_entries=3)
def run(key: str, _signal, fs: float, method: str, target: float):
    return compute(_signal, fs, method, target)


def run_private(key: str, signal, fs: float, method: str, target: float):
    """A visitor's own file: the result is kept for this visit only, never in the shared cache."""
    slot = "own_deep" if method == "deep" else "own_forest"      # both are kept while comparing
    if st.session_state.get(slot, (None, None))[0] != key:
        with st.spinner("Analysing the recording ..."):
            st.session_state[slot] = (key, compute(signal, fs, method, target))
    return st.session_state[slot][1]


@st.cache_data
def read_demo_index(path: str, modified: float) -> dict:
    return {d["id"]: d for d in json.loads(Path(path).read_text())}


def demo_index() -> dict:
    """Cached per file and modification time: a demo folder made while the app runs is picked up."""
    f = DEMO_DIR / "index.json"
    return read_demo_index(str(f), f.stat().st_mtime) if f.exists() else {}


def signal_key(sig: np.ndarray, fs: float) -> str:
    return hashlib.md5(np.ascontiguousarray(sig, dtype="float32").tobytes()).hexdigest()[:16] + f"_{fs:g}"


def safe(text, limit: int = 80) -> str:
    """Text that came from a file (name, column, line): shown as plain text only. Takes out what
    the page or the PDF would treat as HTML, a link, a picture or a formula."""
    out = re.sub(r"[<>\[\]`$*\\!]", " ", str(text)).replace("://", " ")
    out = re.sub(r"(?i)www\.", "www ", out)
    return out if len(out) <= limit else out[:limit] + "..."


def read_file(filename: str, data: bytes, entered_fs: float, comma: str | None = None):
    """The ECG column of an uploaded file, its sampling rate and how the file was read.
    Asks only when the file itself does not tell what a comma means."""
    table = parse_signal(filename, data, comma=None if comma == "auto" else comma)
    if table.attrs.get("comma_ambiguous"):
        text = data.decode("utf-8-sig", errors="replace")
        example = next((ln.strip() for ln in text.splitlines() if "," in ln), "1,5")
        with st.sidebar:
            answer = st.radio(f"A line of this file is “{safe(example)}”. What is it?", ["decimal", "separator"],
                              index=None, format_func={"decimal": "One number with a fraction",
                                                       "separator": "Two separate values"}.get)
        if answer is None:
            st.info("The comma in this file can be read in two ways. Choose one in the left panel.")
            st.stop()
        table = parse_signal(filename, data, comma=answer)
    times = time_columns(table)
    columns = [c for c in table.columns if c not in times]
    if not columns:
        raise ValueError("it only holds time or a sample counter, no ECG column")
    col, rate_fs, rate_from = columns[0], entered_fs, None
    with st.sidebar:
        if len(columns) > 1:
            col = st.selectbox("Column with the ECG", columns, format_func=safe)
        found = [(c, r) for c in times if (r := time_rate(table, c)) is not None]
        if found:
            c, r = found[0]
            if not 50.0 <= r <= 2000.0:
                st.warning(f"Column {safe(c)} gives {r:g} Hz, outside 50-2000 Hz. Check the sampling rate.")
            elif st.checkbox(f"Sampling rate from column {safe(c)}: {r:g} Hz", value=True):
                rate_fs, rate_from = r, f"from column {safe(c)}"
            elif abs(r - entered_fs) > 0.02 * r:
                st.warning(f"Entered {entered_fs:g} Hz, but column {safe(c)} suggests {r:g} Hz.")
    parts = [f"ECG column “{safe(col)}” ({len(columns)} in the file)"]
    if table.attrs.get("comma"):
        parts.append({"decimal": "comma = decimal sign", "separator": "comma = column separator"}[table.attrs["comma"]])
    parts.append(f"{rate_fs:g} Hz " + (rate_from or "(set in the app, not read from the file: check it)"))
    note = (" · ".join(parts), rate_from is None)
    return table[col].to_numpy(dtype=float), rate_fs, note


def demo_picked() -> None:
    """Choosing a demo removes the uploaded file: a new uploader key makes it empty."""
    if st.session_state.get("demo_id"):
        st.session_state["upload_n"] = st.session_state.get("upload_n", 0) + 1


def file_picked() -> None:
    st.session_state["demo_id"] = None


# ---------------------------------------------------------------- sidebar: recording and settings
signal, name, fs, read_note = None, "", 250.0, None
data_source = ""          # filled for demo recordings only
with st.sidebar:
    st.header("Recording")
    agreed = True
    if PUBLIC:
        st.warning("Your file is sent to the server of this site (outside the EU), analysed in memory "
                   "and not saved by the program. Upload only anonymised recordings.")
        agreed = st.checkbox("The file holds no personal data, and I know this is not a medical diagnosis")
    up = st.file_uploader("One-column CSV, TXT or .npy", type=["csv", "txt", "npy"],
                          key=f"upload{st.session_state.get('upload_n', 0)}", on_change=file_picked,
                          disabled=not agreed, max_upload_size=MAX_MB if PUBLIC else None)
    if not agreed:
        up = None
    demos = demo_index()
    demo_id = None
    if demos:
        demo_id = st.selectbox("Or try a demo recording", [None, *demos],
                               format_func=lambda i: "None" if i is None else demos[i]["title"],
                               key="demo_id", on_change=demo_picked)
    mode, compare = "forest", False
    if DEEP_FILE.exists():
        mode = st.radio("Detector", list(MODES), format_func=MODES.get, key="mode")
        compare = mode == "both"          # the verdict and the findings stay with the main detector
    with st.expander("Advanced settings"):
        fs = st.number_input("Sampling rate, Hz", 50.0, 2000.0, 250.0, step=10.0)
        method = st.selectbox("Method", list(METHODS), format_func=METHODS.get,
                              help="Features of the Isolation Forest; not used by the autoencoder.")
        comma = st.selectbox("Comma in the file", ["auto", "decimal", "separator"],
                             format_func={"auto": "Automatic", "decimal": "Decimal sign",
                                          "separator": "Column separator"}.get)
        st.caption("The defaults are the ones used in the evaluation.")
    if not PUBLIC:
        st.caption("Everything runs on this computer. The recording is not uploaded anywhere.")

forest_method = method
if mode == "deep":
    method = "deep"

if method != "deep" and not (MODELS / f"detector_{method}.pkl").exists():
    st.error(f"No detector file for the method {method}: run "
             f"`python scripts/build_detector.py --transform {method} --out {MODELS}` once.")
    st.stop()

if up is not None or (os.environ.get("ECG_PRELOAD") and not demo_id):
    path = None if up is not None else Path(os.environ["ECG_PRELOAD"])
    filename = up.name if up is not None else path.name
    try:
        data = up.getvalue() if up is not None else path.read_bytes()
        if PUBLIC:
            check_upload(filename, data)
        with one_at_a_time():                  # reading a big file also takes much memory
            signal, fs, read_note = read_file(filename, data, fs, comma)
        if PUBLIC:
            check_length(len(signal), fs)
    except ValueError as e:
        st.error(f"Cannot read {safe(filename)}: {safe(e, 200)}")
        st.stop()
    name = safe(Path(filename).stem)
elif demo_id:
    d = demo_index()[demo_id]
    signal, fs, name = np.load(DEMO_DIR / d["file"]).astype(float), float(d["fs"]), d["title"]
    data_source = f"{d['source']}, PhysioNet, ODC-By 1.0 (excerpt, one channel)"
    st.session_state["demo_note"] = f"Demo: {d['note']}. Source: {d['source']} (PhysioNet, open data)."

# ---------------------------------------------------------------- start screen
st.title("ECG Anomaly Search")
st.caption("Label-free search for atypical beats and irregular rhythm in long ECG recordings. "
           "Research tool, not a medical device.")
if signal is None:
    st.subheader("Find atypical beats in a long ECG, without any labels")
    st.write("Upload a recording in the left panel. The program marks where to look: clusters of "
             "atypical beats and stretches of irregular rhythm. Hours of ECG take about a minute.")
    if PUBLIC:
        st.write(f"This site takes recordings up to 2 hours (250 Hz) and {MAX_MB} MB. For longer ones, or "
                 "for data that must not leave your computer, run the program locally.")
    a, b, c = st.columns(3)
    a.markdown("**1. Add a recording**\n\nSet the sampling rate under Advanced settings if it is not 250 Hz.")
    b.markdown("**2. Read the verdict**\n\nA short summary says whether a review is recommended and why.")
    c.markdown("**3. Review the findings**\n\nSee the ECG around each finding, confirm or dismiss it, download a PDF report.")
    st.info(DISCLAIMER)
    st.stop()

if demo_id and up is None:
    st.info(st.session_state.get("demo_note", ""))
if len(signal) < fs * 20:
    st.error("The recording is shorter than 20 seconds: too short to analyse.")
    st.stop()

base_key = signal_key(signal, fs)
key = base_key + f"_{method}"
if st.session_state.get("mode_shown") != mode:      # a report made in another mode is not offered
    st.session_state.update(mode_shown=mode, report=None)
own = PUBLIC and (up is not None or not demo_id)
analyse = run_private if own else run
res, summ = analyse(key, signal, fs, method, TARGET)
if st.session_state.get("key") != key:                       # new recording or new settings
    st.session_state.update(key=key, sel=1, status={}, report=None)
status: dict = st.session_state["status"]
dur = len(signal) / fs

# ---------------------------------------------------------------- verdict banner
s = summ.stats
review = summ.level == "review"
color, tone = ("#d97a0b", "#8a4a07") if review else ("#2f7d54", "#1f6b43")
if summ.level == "insufficient":
    color, tone = "#6b7385", "#3f4656"
title = verdict_title(summ.level, bool(res.skipped))
items = "".join(f'<li class="n">{r}</li>' if r.startswith("Note:") else f"<li>{r}</li>" for r in sorted(summ.reasons, key=lambda r: r.startswith("Note:")))
st.markdown(f'<div class="banner" style="--c:{color};--t:{tone}"><h3>{title}</h3><ul>{items}</ul></div>',
            unsafe_allow_html=True)
if read_note:
    line = f"File read as: {read_note[0]} · length {clock(dur)}"
    (st.warning if read_note[1] else st.info)(line)
hr = "" if s["hr_median"] != s["hr_median"] else f" · heart rate median {s['hr_median']:.0f} bpm"
if method == "deep":
    st.warning("Research mode: autoencoders trained on healthy people. In the evaluation it was weaker "
               "than the main detector (lower AUROC on all four test sets), and the verdict rule was "
               "not checked with it. Use the Isolation Forest to decide what to review.")
settings = f"Method: {NAMES[method]} · Sampling rate: {fs:g} Hz"
if read_note:
    settings = f"Method: {NAMES[method]} · File read as: {read_note[0]}"          # the note already names the sampling rate
st.caption(f"{name} · {clock(dur)} · {s['beats']:,} beats · {s['episodes']} alarm episodes "
           f"({res.episodes_per_hour:.1f} per hour){hr}")
st.markdown(f'<p class="note"><b>Settings used:</b> {settings}</p>', unsafe_allow_html=True)
st.markdown('<p class="note">Findings are hints for a specialist, not a diagnosis. '
            "Not every alarm episode is an arrhythmia: on four test databases there were 1 to 28 false "
            "alarm episodes per hour. The method learns "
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
        when = clock(f.start) if f.kind == "atypical" else f"{clock(f.start)}–{clock(f.end)}"
        mark_txt = {"confirmed": "✔ ", "dismissed": "✖ "}.get(status.get(f.n), "")
        st.button(f"{mark_txt}{f.n}. {when} · {f.label}", key=f"find{f.n}",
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

# ---------------------------------------------------------------- autoencoder pictures and comparison
def show(figure) -> None:
    st.pyplot(figure)
    plt.close(figure)


other = None
if compare:
    second = forest_method if method == "deep" else "deep"
    if second == "deep" or (MODELS / f"detector_{second}.pkl").exists():
        other = analyse(base_key + f"_{second}", signal, fs, second, TARGET)
if method == "deep" or other is not None:
    both = {method: (res, summ)}
    if other is not None:
        both[second] = other
    order = sorted(both, key=lambda m: m == "deep")           # the main detector first
    label = {m: NAMES[m] if m == "deep" else f"Isolation Forest, {m.upper()}"
             for m in order}
    if other is not None:
        st.subheader("Comparison of the two detectors")
        st.caption("Same recording, same window, both with their fixed thresholds. The verdict, the findings, "
                   "the episode table and the PDF come from the Isolation Forest.")
        for m in order:
            st.markdown(f"**{label[m]}**")
            show(plot_alarms(signal, fs, both[m][0], start, float(window)))
    st.markdown("**What the autoencoder expected**")
    st.caption("Black: the recording. Red: each beat as restored from its neighbours alone, without "
               "seeing it. This is one of the three parts of the autoencoder score.")
    show(plot_expected(*expected_beats(get_detector("deep"), signal, fs, both["deep"][0].table,
                                       start, float(window))))
    if other is not None:
        st.dataframe([{"detector": label[m], "alarmed beats": int(r.table["alarm"].sum()),
                       "alarm episodes": len(r.episodes),
                       "episodes per hour": round(r.episodes_per_hour, 1),
                       "verdict": verdict_title(sm.level, bool(r.skipped))}
                      for m in order for r, sm in [both[m]]], hide_index=True)
        forest_hit, deep_hit = (set(both[m][0].table.loc[both[m][0].table["alarm"], "sample"])
                                for m in order)
        st.caption(f"Beats alarmed by both: {len(forest_hit & deep_hit)} · only by the Isolation "
                   f"Forest: {len(forest_hit - deep_hit)} · only by the autoencoder: "
                   f"{len(deep_hit - forest_hit)}. Without a specialist's labels this shows where "
                   "they differ, not which one is right.")
        for m in order:
            st.markdown(f"**Whole recording: {label[m]}**")
            show(plot_overview(both[m][0], dur))

if other is None:                       # in a comparison both overviews are shown above
    st.subheader("Whole recording")
    st.caption("Bars: alarm episodes per time bin (grey: in a noisy stretch). Blue strip: irregular rhythm."
               + (" Pink: no reliable signal, not analysed." if res.skipped else ""))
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
report_note = (" · verdict rule not checked for this mode" if method == "deep" else
               " · The report shows the Isolation Forest only" if compare else "")
if st.button("Prepare PDF report"):
    with st.spinner("Writing the report ..."), one_at_a_time():
        st.session_state["report"] = build_report_pdf(res, signal, fs, summ, name, status, settings=settings + report_note,
                                                      source=data_source)
if st.session_state.get("report"):
    st.download_button("Download the PDF report", st.session_state["report"],
                       f"{name}_report.pdf", "application/pdf")
    st.caption("The report contains the review marks set so far. Prepare it again after changing them.")
