# API

[English](api.md) | **Slovenčina**

Základná adresa: `https://ecg-anomaly.vercel.app` (lokálne: `http://127.0.0.1:8000`). Interaktívny popis:
`/docs`. Kľúč netreba. Výskumný nástroj, nie zdravotnícka pomôcka; posielajte len anonymizované záznamy.

| Metóda a cesta | Účel |
|---|---|
| `GET /health` | nainštalované metódy, autoenkodér, limit veľkosti |
| `GET /demos` | ukážkové záznamy |
| `POST /analyze` | verdikt, nálezy a alarmové epizódy súboru (JSON) |
| `POST /report` | PDF správa zo súboru alebo ukážky |
| `POST /view` | údaje a grafy pre webovú stránku |

## Polia formulára (`multipart/form-data`)

| Pole | Predvolené | Význam |
|---|---|---|
| `file` | | `.csv`, `.txt` alebo `.npy` |
| `demo` | | id ukážky namiesto súboru (`/report`, `/view`) |
| `fs` | z časového stĺpca, inak 250 | vzorkovacia frekvencia, 50-2000 Hz |
| `method` | `dct` | `dct`, `dft`, `haar`, `db2` |
| `detector` | `forest` | `forest`, `deep`; pri `/view` aj `both` |
| `comma` | `auto` | `decimal` alebo `separator`, ak je čiarka nejednoznačná |
| `column` | prvý | názov alebo číslo stĺpca EKG |
| `marks` | | len `/report`, napr. `{"1": "confirmed", "2": "dismissed"}` |

## Príklady

```bash
curl -F file=@recording.csv -F fs=360 https://ecg-anomaly.vercel.app/analyze
curl -F demo=mitdb_207 https://ecg-anomaly.vercel.app/report -o report.pdf
```

V PowerShelli vo Windows píšte `curl.exe` namiesto `curl`.

Odpoveď `/analyze` (skrátená):

```json
{
  "verdict": {"level": "review", "title": "Review recommended", "reasons": ["..."]},
  "read": {"column": "column 1", "sampling_rate_hz": 250.0, "duration": "30:00", "detector": "forest"},
  "stats": {"beats": 2239, "episodes": 32, "rate_per_hour": 64.0, "irregular_share": 0.2194},
  "findings": [{"n": 1, "type": "Atypical beats", "time": "25:33 - 27:27", "text": "..."}],
  "episodes_total": 32,
  "episodes": [{"start": 10.716, "end": 10.716, "n_beats": 1, "noisy": false}],
  "disclaimer": "..."
}
```

Vráti sa najviac 1000 epizód.

## Chyby

| Kód | Význam |
|---|---|
| 411 | chýba `Content-Length` |
| 413 | príliš veľký súbor |
| 422 | nečitateľný súbor alebo zlé pole; dôvod je v `detail` |
| 429 | priveľa požiadaviek (firewall hostingu) |
| 503 | server je zaneprázdnený, skúste neskôr |
