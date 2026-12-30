# Inštalácia a nasadenie

[English](deployment.md) | **Slovenčina**

## Lokálne

Python 3.12.

```bash
pip install -r requirements.txt -r requirements-api.txt
pip install -e . --no-deps
python -m uvicorn ecg_anomaly.web.api:app --app-dir src     # http://127.0.0.1:8000
streamlit run scripts/app.py --server.address localhost     # http://localhost:8501
```

Vo Windows po inštalácii spustí `start.bat` aplikáciu Streamlit.

## Docker (aplikácia Streamlit)

Obraz pri zostavení natrénuje lesy, preto musí najprv existovať `data/processed` (pozri Opätovné
zostavenie).

```bash
docker compose up --build        # http://localhost:8501
```

## Vercel (verejná stránka a API)

Treba Node.js a bezplatný účet Vercel (plán Hobby, nekomerčné použitie).

```bash
python scripts/make_vercel.py    # vytvorí vercel_app/ len s tým, čo server potrebuje
cd vercel_app
npx vercel --prod
```

- Git repozitár k projektu vo Verceli nepripájajte: `vercel_app/` nie je v Gite.
- Skript pripne verzie knižníc z vášho počítača, aby sa uložené detektory na serveri načítali.
- Veľkosť požiadavky je na Verceli obmedzená, preto stránka prijíma súbory do 4 MB.
- Vo Firewalle projektu pridajte limit, napríklad 60 požiadaviek za 60 s na IP.
- Stránku aktualizujete rovnakými tromi príkazmi.

## Nastavenia

| Premenná | Význam | Predvolené |
|---|---|---|
| `ECG_MODELS` | priečinok so súbormi detektorov | `models` |
| `ECG_MAX_MB` | najväčší nahraný súbor | 30 (Vercel: 4) |

## Opätovné zostavenie a testy

```bash
python scripts/download_data.py --db mitdb --dest data/raw/mitdb
python scripts/research/phase2_build_features.py --data-dir data/raw/mitdb --fs 250
python scripts/build_detector.py --features data/processed --out models
python scripts/build_deep_detector.py      # autoenkodér; treba torch, nsrdb a svdb
python scripts/make_figures.py             # grafy v README
python scripts/check_deep_fit.py           # pretrénovanie autoenkodérov (na CPU hodiny)
pip install pytest && pytest
python scripts/e2e_app.py                  # test v prehliadači, treba playwright
```
