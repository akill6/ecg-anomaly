# How the application is built

**English** | [Slovenčina](architecture.sk.md)

## Data flow

```mermaid
flowchart TD
  A[CSV / TXT / npy] --> B[Upload check and reading<br/>upload_check.py, io.py]
  B --> C[Gaps and flat line<br/>gaps.py] --> D[Resample to 250 Hz]
  D --> E[Filter 0.5-40 Hz] --> F[R peaks] --> G[29 features per beat]
  G --> H[Per-patient scaling<br/>previous 300 beats] --> I[5 Isolation Forests<br/>mean score]
  I --> J[Threshold -> alarm episodes]
  F --> K[Irregular rhythm<br/>30 s RR windows]
  D --> L[Signal-quality hint]
  J --> M[Summary and verdict<br/>summary.py]
  K --> M
  L --> M
  M --> N[Streamlit screen, CSV, PDF]
```

## Steps

1. **Reading** (`demo/io.py`): finds the separator, decimal comma, header, time columns; asks only when
   a comma can mean two things.
2. **Gaps** (`stream/gaps.py`): dropouts up to 0.02 s are interpolated; missing samples or a flat line
   of 1 s or more are not analysed (with a 2 s margin) and are reported.
3. **Filtering** (`preprocessing/filters.py`): high-pass 0.5 Hz, low-pass 40 Hz, zero phase.
4. **R peaks** (`beats/rpeaks.py`): Pan-Tompkins style with search-back. On MIT-BIH (paced records
   excluded) it missed 324 of 100,733 annotated beats.
5. **Beats**: window from 0.25 s before to 0.45 s after the R peak.
6. **Features** (29): 11 rhythm (RR intervals), 8 shape, 3 sparsity (the basis chosen: DCT, DFT, Haar
   or db2), 2 P-wave, 5 comparisons with the patient's own template.
7. **Scaling**: amplitude-type features are scaled with the patient's previous 300 beats, so it also
   works on a live stream. The model is never retrained on the user's recording.
8. **Model**: five Isolation Forests (200 trees, different seeds), scores averaged. Fitted without
   labels on 51,477 beats of MIT-BIH DS1. The threshold corresponds to a chosen number of false alarm
   episodes per hour, measured out of fold.
9. **Irregular rhythm** (`stream/af.py`): 30 s windows, step 5 s; irregular when the normalised MAD of
   successive RR differences exceeds 0.084.
10. **Verdict** (`demo/summary.py`): "Review recommended" if at least 5 alarmed beats form a cluster
    (gaps under 30 s) or at least 20 % of the analysed time is irregular. Noisy beats are excluded.
11. **Signal hint** (`stream/noise_warning.py`): 10 s windows with kurtosis < 6 and beat correlation
    < 0.90; a 10 min stretch is reported above 30 % such windows. It changes no result.

## Application and protection

- `scripts/app.py` is the Streamlit interface; all computation is in `src/ecg_anomaly` and has tests.
- `public_app.py` switches on public mode: consent before upload; only `.csv`, `.txt`, `.npy` with
  numbers; 30 MB, 2 h, table-size limit; one heavy job at a time; visitors' results are not put in the
  shared cache; internal errors are hidden; text from a file is shown as plain text.
- Detector files are pickles; the app loads only the project's own files.

## Rebuilding and testing

```bash
python scripts/download_data.py --db mitdb --dest data/raw/mitdb
python scripts/phase2_build_features.py
python scripts/build_detector.py --features data/processed --out models
pip install pytest && pytest
python scripts/e2e_app.py     # browser test, needs playwright
```
