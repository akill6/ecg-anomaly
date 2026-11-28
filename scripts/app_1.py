"""Streamlit demo: pick a recording and a sparsity transform, see where the alarms are.

    pip install streamlit
    streamlit run scripts/app.py

Needs data/processed (development features) and a PhysioNet folder with records, or you can
upload a one-column CSV / .npy signal.
"""

from pathlib import Path

import numpy as np
import streamlit as st

from ecg_anomaly.data import load_record
from ecg_anomaly.demo import analyze, annotate, evaluate_annotated, fit_detector, plot_alarms, plot_overview
from ecg_anomaly.features import TRANSFORMS, load_dataset
from ecg_anomaly.features.dataset import list_records

st.set_page_config(page_title="ECG anomaly search", layout="wide")
st.title("Unsupervised anomaly search in long ECG recordings")
st.caption("Hand features + Isolation Forest, trained without labels. The transform only changes "
           "the sparsity features. This is a screening aid, not a diagnosis.")

NAMES = {"dct": "DCT", "dft": "DFT", "haar": "DWT Haar", "db2": "DWT db2"}


@st.cache_resource(show_spinner="Loading development data ...")
def dev_data(path: str):
    table, _, durations = load_dataset(path)
    return table[table.split.isin(["train", "val"])].reset_index(drop=True), durations


@st.cache_resource(show_spinner="Fitting 5 forests and the out-of-fold thresholds (about a minute or two) ...")
def detector(path: str, transform: str):
    dev, durations = dev_data(path)
    return fit_detector(dev, durations, transform)


with st.sidebar:
    feats = st.text_input("Development features folder", "data/processed")
    transform = st.selectbox("Sparsity transform", TRANSFORMS, format_func=NAMES.get)
    target = st.slider("Wanted false alarm episodes per hour", 1, 60, 10)
    st.caption("On a new recording the real number is typically 0.7-1.3 times the wanted one.")
    source = st.radio("Recording", ["PhysioNet folder", "Upload file"])

if not Path(feats, "features.csv.gz").exists():
    st.error(f"{feats}/features.csv.gz not found. Build the development features first.")
    st.stop()

rec, signal, fs, name = None, None, 250.0, "upload"
if source == "PhysioNet folder":
    with st.sidebar:
        folder = st.text_input("Folder", "data/raw/mitdb")
        names = list_records(folder) if Path(folder).exists() else []
        pick = st.selectbox("Record", names) if names else None
    if pick:
        rec = load_record(pick, folder, target_fs=250.0)
        signal, fs, name = rec.signal, rec.fs, pick
else:
    with st.sidebar:
        up = st.file_uploader("One-column CSV or .npy", type=["csv", "npy"])
        fs = st.number_input("Sampling rate [Hz]", 50.0, 2000.0, 250.0)
    if up is not None:
        signal = np.load(up) if up.name.endswith(".npy") else np.loadtxt(up, delimiter=",", ndmin=1)
        signal, name = np.asarray(signal, dtype=float).ravel(), Path(up.name).stem
if signal is None:
    st.info("Choose a recording in the sidebar.")
    st.stop()

det = detector(feats, transform)
with st.spinner("Analysing ..."):
    res = analyze(det, signal, fs, target, record=name)
c = st.columns(4)
c[0].metric("Length", f"{len(signal) / fs / 60:.1f} min")
c[1].metric("Beats", f"{len(res.table):,}")
c[2].metric("Alarm episodes", f"{len(res.episodes)}")
c[3].metric("Per hour", f"{res.episodes_per_hour:.1f}")
if rec is not None:
    m = evaluate_annotated(annotate(res, rec), len(signal) / fs)
    st.success(f"Against the annotations: {m['detected']} of {m['episodes']} anomaly episodes found "
               f"({m['sens_episode']:.0%}); false alarm episodes {m['false_episodes_per_hour']:.1f} per hour.")

minutes = len(signal) / fs / 60
st.subheader("Whole recording")
st.pyplot(plot_overview(res, len(signal) / fs))
st.subheader("ECG window")
width = st.select_slider("Window [s]", [10, 20, 30, 60, 120], 30)
start = st.slider("Start [min]", 0.0, max(minutes - width / 60, 0.1), 0.0, 0.5)
if len(res.episodes):
    first = res.episodes[res.episodes.start >= start * 60].start
    st.caption("Next alarm after the window start: "
               + (f"{first.iloc[0] / 60:.2f} min" if len(first) else "none"))
st.pyplot(plot_alarms(signal, fs, res, start * 60, width,
                      None if rec is None else rec.ann_samples,
                      None if rec is None else rec.ann_symbols))
st.subheader("Irregular rhythm (possible atrial fibrillation)")
st.caption("Blue strip under the trace. Based on RR irregularity in 30 s windows; ectopic beats and "
           "some other arrhythmias can also trigger it.")
if res.af_episodes is not None and len(res.af_episodes):
    st.dataframe(res.af_episodes.round(1), use_container_width=True)
else:
    st.write("none found")
st.subheader("Alarm episodes")
st.dataframe(res.episodes.round(2), use_container_width=True)
st.download_button("Download episodes (CSV)", res.episodes.to_csv(index=False), f"{name}_episodes.csv")
