# ECG Anomaly Search

[![tests](https://github.com/akill6/ecg-anomaly/actions/workflows/tests.yml/badge.svg)](https://github.com/akill6/ecg-anomaly/actions/workflows/tests.yml)

**English** | [Slovenčina](README.sk.md)

Search for atypical heartbeats and irregular rhythm in long single-lead ECG recordings, learned
**without annotations**. Web app, public API and local app in Python.

**Live demo:** https://ecg-anomaly.vercel.app · **Author:** Anzhelika Nikolaieva

> **Research project, not a medical device.** It points a specialist to places worth reading. It misses
> most supraventricular beats: "nothing found" does not mean "healthy".

## Key results

Learned without labelled anomalies and checked on patients the models did not learn from:

- **AUROC 0.975** (Isolation Forest) and **0.955** (autoencoder) on European ST-T, 90 records opened once,
  after all choices were made.
- **AUROC 0.97** (Isolation Forest) on the long-term database LTDB, with 1.4 false alarm episodes per hour.
- The autoencoder, trained only on healthy people, finds **83 % of atypical episodes** on the MIT-BIH test
  patients (at 18.7 false episodes per hour).
- Working web page, REST API, Streamlit app and PDF report.

![Verdict and findings](docs/img/02_verdict.png)

## Engineering highlights

- **End to end:** signal processing, machine learning, REST API, web interface and PDF reports in one
  Python project.
- **Two detectors** on the same ECG: Isolation Forest and a PyTorch 1D-CNN autoencoder, run in production
  with NumPy only.
- **Deployment:** FastAPI on Vercel, Streamlit in Docker, one-click start on Windows.
- **Safe uploads:** file type, size and content are checked; recordings are not stored.
- **Reproducible evaluation:** settings chosen on development patients, a final database opened once,
  scripts and raw outputs in the repository.
- **Tested:** more than 270 automated tests, documentation in English and Slovak.

## Contents

[What it does](#what-it-does) · [Method](#method) · [Results](#results) ·
[Screenshots](#screenshots) · [Run it](#run-it) ·
[Limitations](#limitations) · [Future work](#future-work)

## What it does

- Reads CSV, TXT or `.npy` and says how the file was understood.
- Gives a verdict: review recommended or no notable findings.
- Lists clusters of atypical beats and stretches of irregular rhythm, strongest first.
- Shows the ECG around each finding; the reader confirms or dismisses it.
- Reports where the signal is missing or possibly unreadable.
- Exports alarm episodes (CSV) and a PDF report.
- Lets two detectors be compared on the same ECG: Isolation Forest and a 1D-CNN autoencoder.

The project continues the bachelor's thesis
[signal-sparsity-dot](https://github.com/akill6/signal-sparsity-dot) (MATLAB: sparsity of ECG in the DFT,
DCT and DWT domains).

## Method

```mermaid
flowchart LR
  A[ECG file] --> B[Checks, gaps,<br/>250 Hz] --> C[SciPy filters<br/>0.5-40 Hz] --> D[R peaks]
  D --> E[29 features<br/>per beat] --> F[Isolation Forest]
  D --> G[Beat windows] --> H[1D-CNN<br/>autoencoders]
  E --> H
  F --> I[Alarm episodes,<br/>rhythm, verdict, PDF]
  H --> I
```

| Stage | What is used |
|---|---|
| Cleaning | SciPy Butterworth filters, zero phase: high-pass 0.5 Hz, low-pass 40 Hz |
| Beats | Pan-Tompkins style R-peak detector with search-back |
| Spectral analysis | Sparsity of each beat in DCT, DFT, DWT Haar or DWT db2 (selectable) |
| Main detector | Five Isolation Forests on 29 rhythm, shape, sparsity and template features |
| Research detector | PyTorch 1D-CNN autoencoders trained only on normal beats of healthy people; the score is the reconstruction error |
| Irregular rhythm | Variability of RR intervals in 30 s windows |

**What "without labels" means here.** Neither detector is fitted with annotations of atypical beats.
The autoencoders learn from beats marked normal in healthy subjects. Annotations of the development
patients (DS1) were used to choose settings, the alarm threshold and the verdict rule.

Details: [docs/architecture.md](docs/architecture.md).

## Results

Both detectors are frozen and use the threshold set in advance for 10 false alarm episodes per hour on
development patients. F = Isolation Forest, AE = autoencoder.

| Database (records) | AUPRC F / AE | AUROC F / AE | Atypical episodes found F / AE | False episodes per hour F / AE |
|---|---|---|---|---|
| MIT-BIH DS2 (22) | 0.590 / 0.610 | 0.887 / 0.833 | 0.70 / 0.83 | 13.1 / 18.7 |
| SVDB (78) | 0.587 / 0.540 | 0.891 / 0.852 | 0.54 / 0.67 | 6.2 / 10.4 |
| LTDB (7, first 4 h) | 0.857 / 0.824 | 0.971 / 0.959 | 0.60 / 0.68 | 1.4 / 26.1 |
| European ST-T (90) | 0.323 / 0.478 | 0.975 / 0.955 | 0.78 / 0.78 | 28.3 / 25.1 |

DS2 and SVDB were looked at several times during development. **European ST-T was never used for any
choice and was opened once**, so it is the cleanest check.

### Autoencoder highlights

Learned only from healthy people, without a single labelled anomaly:

- **Finds more atypical episodes** than the Isolation Forest at the fixed threshold: 0.83 against 0.70 on
  DS2, 0.67 against 0.54 on SVDB, 0.68 against 0.60 on LTDB, equal (0.78) on European ST-T. On the first
  three this comes with more false alarms.
- **Strong on ventricular beats:** 0.79 found on DS2 (forest 0.46), 0.88 on European ST-T.
- **Ahead on the untouched database:** on European ST-T, AUPRC 0.48 against 0.32, and higher sensitivity
  at 5, 10 and 20 false alarms per hour.

### At the same number of false alarms

![Sensitivity at equal false-alarm rates](docs/img/fig_equal_alarms.png)

At 10 false episodes per hour the autoencoder finds more atypical beats on DS2 (0.37 against 0.19) and
European ST-T (0.48 against 0.26). On SVDB and LTDB it does not (0.35 against 0.39, 0.57 against 0.60).

### Conclusions

- Label-free search works especially well for ventricular beats and shows a reader where to look.
- The Isolation Forest is the main detector: higher AUROC on all four databases and explainable features.
- The autoencoder adds sensitivity: it finds more atypical episodes on three of the four databases.

Full tables, further figures, validation of the networks and the alternatives that were compared:
[docs/experiments.md](docs/experiments.md).

## Screenshots

**Start page**
![Start page](docs/img/01_start.png)

**Findings and the ECG around them**
![Findings](docs/img/03_review.png)

**Whole recording**
![Whole recording](docs/img/04_recording.png)

**Comparison of the two detectors (record 119)**
![Comparison](docs/img/05_compare.png)

**Irregular rhythm (AFDB 04015)**
![Irregular rhythm](docs/img/06_irregular.png)

**Healthy subject (NSRDB 16265)**
![No notable findings](docs/img/07_healthy.png)

**Uploaded file**
![Uploaded file](docs/img/08_own_file.png)

**PDF report**

<img src="docs/img/09_report_summary.png" alt="Report summary" width="400"> <img src="docs/img/10_report_ecg.png" alt="Report ECG" width="400">

## Run it

Python 3.12.

```bash
git clone https://github.com/akill6/ecg-anomaly.git
cd ecg-anomaly
pip install -r requirements.txt -r requirements-api.txt
pip install -e . --no-deps
python -m uvicorn ecg_anomaly.web.api:app --app-dir src     # web page and API: http://127.0.0.1:8000
streamlit run scripts/app.py --server.address localhost     # local app, larger files
```

Docker, Windows and Vercel: [docs/deployment.md](docs/deployment.md). API: [docs/api.md](docs/api.md).

**Input:** one ECG column (time and counter columns are recognised), 250 Hz unless stated, at least 20 s,
at most 2 h. File size: 4 MB on the public site, 30 MB locally by default.

## Limitations

- A research tool, not validated clinically; one ECG lead.
- Supraventricular beats are detected much less reliably than ventricular ones.
- The number of false alarms varies between recordings (1.4 to 28.3 episodes per hour across databases).
- The input is assumed to be a readable ECG.

## Future work

- Better detection of supraventricular beats with P-wave analysis.
- An alarm threshold that adapts to each recording.
- A signal quality check and autoencoders trained on more healthy people.
- Evaluation on current Holter and wearable recordings with a cardiologist.

## Privacy

Run locally, nothing leaves the computer. The public site sends the file to a server (Vercel, Frankfurt),
analyses it in memory and does not store it: upload only anonymised recordings.

## Project layout

```
src/ecg_anomaly/     library: preprocessing, beats, features, stream, deep, demo, web (API and page)
scripts/             app.py, build and deploy tools
scripts/research/    experiments behind every number in docs/experiments.md
models/              fitted detectors
demo_data/           five demo recordings
docs/                documentation, figures, result files
tests/               pytest
```

## Licence

Code and documentation: [MIT](LICENSE). ECG data and material derived from it:
[DATA_LICENSES.md](DATA_LICENSES.md) (PhysioNet, ODC-By 1.0).
