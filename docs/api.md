# API

**English** | [Slovenčina](api.sk.md)

Base URL: `https://ecg-anomaly.vercel.app` (local: `http://127.0.0.1:8000`). Interactive description:
`/docs`. No key is needed. Research tool, not a medical device; send only anonymised recordings.

| Method and path | Purpose |
|---|---|
| `GET /health` | installed methods, autoencoder, size limit |
| `GET /demos` | demo recordings |
| `POST /analyze` | verdict, findings and alarm episodes of a file (JSON) |
| `POST /report` | PDF report of a file or a demo |
| `POST /view` | data and charts for the web page |

## Form fields (`multipart/form-data`)

| Field | Default | Meaning |
|---|---|---|
| `file` | | `.csv`, `.txt` or `.npy` |
| `demo` | | demo id instead of a file (`/report`, `/view`) |
| `fs` | from the time column, else 250 | sampling rate, 50-2000 Hz |
| `method` | `dct` | `dct`, `dft`, `haar`, `db2` |
| `detector` | `forest` | `forest`, `deep`; `/view` also `both` |
| `comma` | `auto` | `decimal` or `separator` if a comma is ambiguous |
| `column` | first | name or number of the ECG column |
| `marks` | | `/report` only, e.g. `{"1": "confirmed", "2": "dismissed"}` |

## Examples

```bash
curl -F file=@recording.csv -F fs=360 https://ecg-anomaly.vercel.app/analyze
curl -F demo=mitdb_207 https://ecg-anomaly.vercel.app/report -o report.pdf
```

On Windows PowerShell write `curl.exe` instead of `curl`.

Reply of `/analyze` (shortened):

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

At most 1000 episodes are returned.

## Errors

| Status | Meaning |
|---|---|
| 411 | no `Content-Length` |
| 413 | file too large |
| 422 | unreadable file or wrong field; `detail` says why |
| 429 | too many requests (hosting firewall) |
| 503 | server busy, retry later |
