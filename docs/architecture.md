# Architecture

**English** | [Slovenčina](architecture.sk.md)

## Data flow

```mermaid
flowchart TD
  A[CSV / TXT / npy] --> B[Upload check and reading] --> C[Gaps, resample to 250 Hz]
  C --> D[Filter 0.5-40 Hz] --> E[R peaks] --> F[29 features per beat]
  F --> G[Scaling on the previous 300 beats] --> H[5 Isolation Forests]
  E --> I[Autoencoder ensemble]
  H --> J[Alarm episodes]
  I --> J
  E --> K[Irregular rhythm]
  J --> L[Summary and verdict]
  K --> L
  L --> M[Web page / API / Streamlit, CSV, PDF]
```

## Steps

1. **Reading** (`demo/io.py`, `demo/upload_check.py`): only numeric tables; separator, decimal comma,
   header and time columns are recognised.
2. **Gaps** (`stream/gaps.py`): dropouts up to 0.02 s are interpolated; missing samples or a flat line of
   1 s or more are not analysed and are reported.
3. **Filtering** (`preprocessing/filters.py`): high-pass 0.5 Hz, low-pass 40 Hz, zero phase.
4. **R peaks** (`beats/rpeaks.py`): Pan-Tompkins style with search-back. On MIT-BIH without paced records
   it missed 324 of 100,733 annotated beats.
5. **Features** (29): 11 rhythm, 8 shape, 3 sparsity (DCT, DFT, Haar or db2), 2 P-wave, 5 comparisons with
   the patient's own template. Amplitude features are scaled causally on the previous 300 beats.
6. **Isolation Forest** (main): five forests of 200 trees, mean score, fitted on 51,477 beats of MIT-BIH
   DS1 without labels.
7. **Autoencoders** (research mode, `demo/deep.py`): trained in PyTorch on normal beats of healthy people
   (MIT-BIH Normal Sinus Rhythm; record 16265 is held out for the demo). Score =
   log(wide) + 0.5 log(masked) + 0.5 log(features): error of the central beat seen in 2.4 s of context;
   error of a beat restored only from its neighbours; error on the 29 features. Inference needs NumPy
   only.
8. **Alarm threshold**: fixed, set for 10 false episodes per hour on DS1.
9. **Irregular rhythm** (`stream/af.py`): 30 s windows, step 5 s; irregular when the normalised median
   absolute deviation of RR differences exceeds 0.084.
10. **Verdict** (`demo/summary.py`): review if at least 5 alarmed beats form a cluster or at least 20 % of
    the analysed time is irregular. Noisy beats are excluded. The rule was calibrated for the forest only.

## Interfaces

| Interface | Entry point | Use |
|---|---|---|
| Web page and API | `src/ecg_anomaly/web/api.py` | public site, integration |
| Streamlit | `scripts/app.py` | local use, larger files |

All analysis code is shared.

## Protection of the public site

- Consent before upload; only `.csv`, `.txt`, `.npy` holding numbers.
- Limits on file size, table size and recording length; one analysis at a time.
- The program stores no uploads and no results; error messages contain no internals.
- Security headers, no cross-origin access, no keys or secrets.
- Request-rate limit in the hosting firewall.
- Detector files are pickles or plain arrays made by this project; uploaded files are never unpickled.
