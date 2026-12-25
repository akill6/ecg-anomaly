# ECG Anomaly Search

**English** | [Slovenčina](README.sk.md)

Label-free search for atypical beats and irregular rhythm in long single-lead ECG recordings.
Author: **Anzhelika Nikolaieva**. It continues the bachelor's thesis
[signal-sparsity-dot](https://github.com/akill6/signal-sparsity-dot) (MATLAB, sparsity of ECG in
DFT / DCT / DWT domains), now in Python.

> **This is a research project, not a medical device.** It gives hints for a specialist, not a
> diagnosis. It misses many supraventricular beats: "nothing found" does not mean "healthy".

- [How the application is built](docs/architecture.md)
- [Experiments: what was adopted and what was not](docs/experiments.md)

## What it does

- Reads CSV, TXT or `.npy` recordings and shows how the file was understood.
- Marks clusters of atypical beats and stretches of irregular rhythm, strongest first.
- Shows the ECG around each finding; the reader confirms or dismisses it.
- Says where the signal is missing or possibly unreadable.
- Exports alarm episodes (CSV) and a PDF report.

## Screenshots

### Start screen (public site mode)
![Start screen](docs/img/01_start.png)

### A demo recording is chosen: verdict
![Verdict](docs/img/02_demo_verdict.png)

### Findings and the ECG around them
![Findings and ECG](docs/img/03_findings_and_ecg.png)

### The whole recording
![Overview](docs/img/04_whole_recording.png)

### Table of alarm episodes and the report
![Table and report](docs/img/05_table_and_report.png)

### Advanced settings
<img src="docs/img/06_advanced_settings.png" alt="Advanced settings" width="300">

### Irregular rhythm (AFDB 04015)
![Verdict, irregular rhythm](docs/img/07_irregular_rhythm.png)
![ECG, irregular rhythm](docs/img/08_irregular_ecg.png)
![Overview, irregular rhythm](docs/img/09_irregular_overview.png)

### A healthy subject (NSRDB 16265)
![No notable findings](docs/img/10_healthy.png)

### An uploaded file
![Uploaded file](docs/img/11_own_file.png)

### More of the interface

**Demo recordings**

<img src="docs/img/15_demo_list.png" alt="Demo recordings" width="280">

**Choice of method (sparsity basis)**

<img src="docs/img/16_method_list.png" alt="Choice of method (sparsity basis)" width="280">

**How to read a comma**

<img src="docs/img/17_comma_list.png" alt="How to read a comma" width="280">

**Choosing the ECG column; sampling rate taken from the time column**

![Choosing the ECG column; sampling rate taken from the time column](docs/img/18_columns_and_rate.png)

**The app asks when a comma is ambiguous**

![The app asks when a comma is ambiguous](docs/img/19_comma_question.png)

**A file without ECG is rejected**

![A file without ECG is rejected](docs/img/20_error.png)

**Missing signal is listed and not analysed**

![Missing signal is listed and not analysed](docs/img/21_missing_signal.png)
![Missing signal is listed and not analysed](docs/img/22_missing_overview.png)

**Warning about a possibly noisy signal**

![Warning about a possibly noisy signal](docs/img/23_noisy.png)

**Review marks: confirmed and not relevant**

![Review marks: confirmed and not relevant](docs/img/24_review_marks.png)

**10 s window**

![10 s window](docs/img/25_window_10s.png)

### PDF report
<img src="docs/img/12_report_page1.png" alt="Report, first page" width="500">

![Report, ECG of the findings](docs/img/13_report_overview.png)
![Report, next page](docs/img/14_report_finding.png)

## Run it

Requires Python 3.12.

```bash
git clone https://github.com/akill6/ecg-anomaly.git
cd ecg-anomaly
pip install -r requirements.txt
pip install -e . --no-deps
streamlit run scripts/app.py --server.address localhost
```

- **Windows:** after installing, double-click `start.bat`.
- **Docker:** `docker compose up --build`, then open http://localhost:8501. The image fits the detectors itself, so
  `data/processed` must exist first (see [rebuilding](docs/architecture.md#rebuilding-and-testing)).
- **Public site:** deploy `public_app.py` (adds consent, strict upload checks and limits).

**Files:** one ECG column (time or counter columns are recognised), default sampling rate 250 Hz.
On the public site: up to 30 MB and 2 hours; for longer recordings run it locally.

## Main results

Unsupervised detector as used in the app, on patients not used to fit it (threshold set for
10 false alarms per hour on development data):

| Database | Beat AUROC | Episode sensitivity | Real false alarms per hour |
|---|---|---|---|
| MIT-BIH DS2 | 0.885 | 0.71 | 13.1 |
| SVDB | 0.886 | 0.55 | 6.5 |
| LTDB (looked at once) | - | 0.70 | 5.4 |

A supervised reference (trained with labels) does much better on DS2 (episode sensitivity 0.89 against
0.53 at the same false-alarm rate): that is the price of working without labels.
More, including the weak points, in [docs/experiments.md](docs/experiments.md).

## Limitations

- Many supraventricular (S) beats are missed.
- The overall verdict asks for review too often: on LTDB sensitivity 0.95 but specificity only 0.25.
- A rhythm that lasts the whole recording is the patient's own "normal" for the beat model; only the
  separate irregular-rhythm rule can find it.
- Irregular rhythm is not the same as atrial fibrillation.
- Evaluated on public research databases only, never clinically validated.

## Privacy and security

Locally nothing leaves the computer. The public site analyses a file in memory and does not save it
with its own code, but the file does travel to a third-party server (USA): upload only anonymised data.
Uploads are limited to plain numeric tables. There is no protection against mass requests.

## Project layout

```
public_app.py   entry of the public site
scripts/        app.py (the application), build_detector.py, evaluation scripts phase*.py, check_fit.py
src/ecg_anomaly data, preprocessing, beats, sparsity, features, models, stream, deep, demo, evaluation
models/         fitted detectors (DCT, DFT, Haar, db2)
demo_data/      five demo recordings
tests/          automated tests (pytest)
```

## Licence

Code and documentation: [MIT](LICENSE). ECG data and material derived from it:
[DATA_LICENSES.md](DATA_LICENSES.md) (PhysioNet, ODC-By 1.0).
