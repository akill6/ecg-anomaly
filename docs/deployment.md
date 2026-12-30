# Installation and deployment

**English** | [Slovenčina](deployment.sk.md)

## Local

Python 3.12.

```bash
pip install -r requirements.txt -r requirements-api.txt
pip install -e . --no-deps
python -m uvicorn ecg_anomaly.web.api:app --app-dir src     # http://127.0.0.1:8000
streamlit run scripts/app.py --server.address localhost     # http://localhost:8501
```

On Windows, `start.bat` starts the Streamlit app after installation.

## Docker (Streamlit app)

The image fits the Isolation Forest detectors while it is built, so `data/processed` must exist first
(see Rebuilding).

```bash
docker compose up --build        # http://localhost:8501
```

## Vercel (public site and API)

Needs Node.js and a free Vercel account (Hobby plan, non-commercial use).

```bash
python scripts/make_vercel.py    # writes vercel_app/ with only what the server needs
cd vercel_app
npx vercel --prod
```

- Do not connect the Git repository to the Vercel project: `vercel_app/` is not in Git.
- The script pins the library versions of your computer, so the saved detectors load on the server.
- Request size on Vercel is limited, so the site takes files up to 4 MB.
- In the project's Firewall add a rate limit, for example 60 requests per 60 s per IP.
- To update the site, run the three commands again.

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `ECG_MODELS` | folder with detector files | `models` |
| `ECG_MAX_MB` | largest upload | 30 (Vercel: 4) |

## Rebuilding and testing

```bash
python scripts/download_data.py --db mitdb --dest data/raw/mitdb
python scripts/research/phase2_build_features.py --data-dir data/raw/mitdb --fs 250
python scripts/build_detector.py --features data/processed --out models
python scripts/build_deep_detector.py      # autoencoder; needs torch, nsrdb and svdb
python scripts/make_figures.py             # figures of the README
python scripts/check_deep_fit.py           # over- and underfitting of the autoencoders (hours on a CPU)
pip install pytest && pytest
python scripts/e2e_app.py                  # browser test, needs playwright
```
