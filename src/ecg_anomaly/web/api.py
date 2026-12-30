"""Public HTTP API and a small upload page, on the same analysis code as the Streamlit app.

Local run:  uvicorn ecg_anomaly.web.api:app --app-dir src      then open http://127.0.0.1:8000

Built for a site open to everyone, without any key or secret:
  * every upload passes the strict check of the public site (plain tables of numbers only);
  * the size is refused from the request header, before the body is read;
  * one analysis at a time; nothing is written by this code (the web framework may buffer an upload
    in a temporary file, deleted when the request ends);
  * error messages never contain internals.
Request-rate limiting belongs to the hosting firewall (server copies do not share memory).

Environment: ECG_MODELS (folder with the detector files, default ``models``), ECG_MAX_MB.
Research tool, not a medical device.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402

from ..demo import analyze, summarize  # noqa: E402
from ..demo.deep import load_deep  # noqa: E402
from ..demo.io import parse_signal, time_columns, time_rate  # noqa: E402
from ..demo.report import DISCLAIMER, build_report_pdf  # noqa: E402
from ..demo.store import load_detector  # noqa: E402
from ..demo.summary import clock, verdict_title  # noqa: E402
from ..demo.upload_check import MAX_MB, check_length, check_upload  # noqa: E402
from . import views  # noqa: E402

STATIC = Path(__file__).parent / "static"
TARGET = 10.0                       # the same fixed threshold as in the app
METHODS = ("dct", "dft", "haar", "db2")
MAX_EPISODES = 1000
BUSY_WAIT_S = 60
_slot = threading.Semaphore(1)


def models_dir() -> Path:
    return Path(os.environ.get("ECG_MODELS", "models"))


def max_bytes() -> int:
    return int(float(os.environ.get("ECG_MAX_MB", MAX_MB)) * 1024 * 1024)


_cache: dict = {}


def detector(name: str):
    """A detector file of our own (never an uploaded one), loaded once."""
    path = models_dir() / ("detector_deep.npz" if name == "deep" else f"detector_{name}.pkl")
    if not path.exists():
        raise HTTPException(422, "this detector is not installed on the server")
    if path not in _cache:
        _cache[path] = load_deep(path) if name == "deep" else load_detector(path)
    return _cache[path]


@contextmanager
def one_at_a_time():
    if not _slot.acquire(timeout=BUSY_WAIT_S):
        raise HTTPException(503, "the server is busy, try again in a minute", {"Retry-After": "60"})
    try:
        yield
    finally:
        _slot.release()


def clean(text, limit: int = 80) -> str:
    """Text that came from the uploaded file (its name, a column name): plain characters only."""
    out = re.sub(r"[<>\[\]`$*\\!\"'\x00-\x1f]", " ", str(text)).replace("://", " ").strip()
    return out[:limit]


def number(value):
    """JSON has no NaN or numpy types."""
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(value) else round(float(value), 4)
    return value


def read_signal(filename: str, data: bytes, fs: float | None, comma: str, column: str):
    """The ECG column, its sampling rate and a description of how the file was read."""
    check_upload(filename, data)
    table = parse_signal(filename, data, comma=None if comma == "auto" else comma)
    if table.attrs.get("comma_ambiguous"):
        raise ValueError("the comma in this file can be read in two ways: set 'comma' to "
                         "'decimal' or 'separator'")
    times = time_columns(table)
    columns = [c for c in table.columns if c not in times]
    if not columns:
        raise ValueError("it only holds time or a sample counter, no ECG column")
    index = 0
    if column:
        names = [clean(c) for c in columns]
        if column in names:
            index = names.index(column)
        elif column.isdigit() and 1 <= int(column) <= len(columns):
            index = int(column) - 1
        else:
            raise ValueError("there is no such ECG column in the file")
    source = "set in the request"
    if fs is None:
        rates = [r for c in times if (r := time_rate(table, c)) is not None and 50 <= r <= 2000]
        fs, source = (rates[0], "from the time column") if rates else (250.0, "assumed, check it")
    info = {"column": clean(columns[index]), "columns_in_file": [clean(c) for c in columns],
            "sampling_rate_hz": fs, "sampling_rate_source": source}
    signal = table[columns[index]].to_numpy(dtype=float)
    check_length(len(signal), fs)
    if len(signal) < fs * 20:
        raise ValueError("the recording is shorter than 20 seconds: too short to analyse")
    return signal, fs, info


def check_settings(fs, method: str, comma: str) -> None:
    if method not in METHODS:
        raise HTTPException(422, f"method must be one of {', '.join(METHODS)}")
    if comma not in ("auto", "decimal", "separator"):
        raise HTTPException(422, "comma must be auto, decimal or separator")
    if fs is not None and not 50 <= fs <= 2000:
        raise HTTPException(422, "fs must be between 50 and 2000 Hz")


def read_upload(file: UploadFile, fs, comma: str, column: str):
    limit = max_bytes()
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"the file is larger than {limit / 1048576:g} MB")
    try:
        return read_signal(file.filename or "", data, fs, comma, column.strip())
    except ValueError as e:
        raise HTTPException(422, f"cannot read the file: {clean(e, 200)}") from None


def run(file: UploadFile, fs, method: str, kind: str, comma: str, column: str):
    """Check the request, read the file and analyse it. Call while holding the slot."""
    check_settings(fs, method, comma)
    if kind not in ("forest", "deep"):
        raise HTTPException(422, "detector must be forest or deep")
    det = detector("deep" if kind == "deep" else method)
    signal, rate, info = read_upload(file, fs, comma, column)
    res = analyze(det, signal, rate, target_per_hour=TARGET)
    info.update(detector=kind, method=None if kind == "deep" else method)
    return signal, rate, info, res, summarize(res)


class LimitBody:
    """Refuse a too large upload from its Content-Length, before the body is read or stored."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            length = dict(scope["headers"]).get(b"content-length", b"")
            limit = max_bytes() + 64 * 1024                     # room for the form fields
            if not length.isdigit():
                await JSONResponse({"detail": "Content-Length is required"}, 411)(scope, receive, send)
                return
            if int(length) > limit:
                msg = f"the file is larger than {max_bytes() / 1048576:g} MB"
                await JSONResponse({"detail": msg}, 413)(scope, receive, send)
                return
        await self.app(scope, receive, send)


app = FastAPI(title="ECG Anomaly Search API", version="0.1.0",
              description="Label-free search for atypical beats and irregular rhythm. "
                          "Research tool, not a medical device. Upload only anonymised recordings.")
app.add_middleware(LimitBody)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith(("/docs", "/redoc")):    # those load their code from a CDN
        response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; "
                                                       "frame-ancestors 'none'; "
                                                       "base-uri 'none'; form-action 'self'")
    if request.method == "POST":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC / "index.html")


@app.get("/app.js", include_in_schema=False)
def script():
    return FileResponse(STATIC / "app.js", media_type="text/javascript")


@app.get("/style.css", include_in_schema=False)
def style():
    return FileResponse(STATIC / "style.css", media_type="text/css")


@app.get("/health")
def health():
    """Which detectors this server has and how large a file it takes."""
    folder = models_dir()
    return {"status": "ok", "methods": [m for m in METHODS if (folder / f"detector_{m}.pkl").exists()],
            "autoencoder": (folder / "detector_deep.npz").exists(), "max_mb": max_bytes() / 1048576}


# Plain "def": FastAPI runs these in a worker thread, so a long analysis does not block the server.
@app.post("/analyze")
def analyze_file(file: UploadFile = File(..., description=".csv, .txt or .npy"),
                 fs: float | None = Form(None, description="Hz; empty: from the time column, else 250"),
                 method: str = Form("dct"), detector: str = Form("forest"),
                 comma: str = Form("auto"), column: str = Form("")):
    """Verdict, findings and alarm episodes of one recording."""
    with one_at_a_time():
        signal, rate, info, res, summ = run(file, fs, method, detector, comma, column)
    episodes = res.episodes.head(MAX_EPISODES).to_dict("records")
    return {
        "verdict": {"level": summ.level, "title": verdict_title(summ.level, bool(res.skipped)),
                    "reasons": summ.reasons},
        "read": {**info, "duration": clock(len(signal) / rate)},
        "stats": {k: number(v) for k, v in summ.stats.items()},
        "findings": [{"n": f.n, "type": f.label, "start_s": number(f.start), "end_s": number(f.end),
                      "time": f"{clock(f.start)} - {clock(f.end)}", "text": f.text}
                     for f in summ.findings],
        "episodes_total": len(res.episodes),
        "episodes": [{k: number(v) for k, v in row.items()} for row in episodes],
        "note": "research mode: the verdict rule was not checked with the autoencoder"
                if detector == "deep" else None,
        "disclaimer": DISCLAIMER,
    }


@app.post("/report", response_class=Response)
def report_file(file: UploadFile | None = File(None), demo: str = Form(""), fs: float | None = Form(None),
                method: str = Form("dct"), detector: str = Form("forest"), comma: str = Form("auto"),
                column: str = Form(""), marks: str = Form("")):
    """The PDF report of one recording (an uploaded file, or a demo recording by its id).
    ``marks``: review marks of the findings, for example {"1": "confirmed", "2": "dismissed"}."""
    try:
        status = {int(k): v for k, v in json.loads(marks or "{}").items() if v in ("confirmed", "dismissed")}
    except (ValueError, AttributeError):
        raise HTTPException(422, "marks must be a JSON object") from None
    with one_at_a_time():
        source = ""
        if demo:
            check_settings(None, method, "auto")
            if detector not in ("forest", "deep"):
                raise HTTPException(422, "detector must be forest or deep")
            signal, rate, entry = demo_signal(demo)
            res = analyze(load_named("deep" if detector == "deep" else method), signal, rate,
                          target_per_hour=TARGET)
            summ, name, source = summarize(res), entry["title"], views.demo_source(entry)
            rate_from = "demo recording"
        elif file is not None:
            signal, rate, info, res, summ = run(file, fs, method, detector, comma, column)
            name = clean(Path(file.filename or "recording").stem) or "recording"
            rate_from = info["sampling_rate_source"]
        else:
            raise HTTPException(422, "send a file or the id of a demo recording")
        how = views.label(detector, method)
        settings = f"Method: {how} · Sampling rate: {rate:g} Hz ({rate_from})"
        if detector == "deep":
            settings += " · verdict rule not checked for this mode"
        pdf = build_report_pdf(res, signal, rate, summ, name, status, settings=settings, source=source)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="ecg_report.pdf"'})


load_named = detector                   # inside the endpoints "detector" is the form field


def demo_signal(demo_id: str):
    if demo_id not in views.demo_index():
        raise HTTPException(422, "there is no such demo recording")
    return views.load_demo(demo_id)


@app.get("/demos")
def demos():
    """The demo recordings that ship with the program, and the disclaimer."""
    return {"demos": [{"id": d["id"], "title": d["title"]} for d in views.demo_index().values()],
            "disclaimer": DISCLAIMER}


@app.post("/view")
def view_file(file: UploadFile | None = File(None), demo: str = Form(""), fs: float | None = Form(None),
              method: str = Form("dct"), detector: str = Form("forest"), comma: str = Form("auto"),
              column: str = Form(""), window: int = Form(30), finding: int = Form(-1),
              start: float | None = Form(None)):
    """What the web page draws: verdict, findings and charts (PNG). ``detector``: forest, deep or
    both. With ``finding`` >= 0 only the charts of that one window are returned."""
    check_settings(fs, method, comma)
    if detector not in ("forest", "deep", "both"):
        raise HTTPException(422, "detector must be forest, deep or both")
    if window not in views.WINDOWS:
        raise HTTPException(422, "window must be 10, 30 or 60")
    if start is not None and not math.isfinite(start):
        raise HTTPException(422, "start must be a number")
    names = ("forest", "deep") if detector == "both" else (detector,)
    main = "deep" if detector == "deep" else "forest"
    with one_at_a_time():
        dets = {n: load_named("deep" if n == "deep" else method) for n in names}
        read = {"name": "", "note": None, "line": None, "warn": False, "columns": []}
        if demo:
            signal, rate, entry = demo_signal(demo)
            read.update(name=entry["title"],
                        note=f"Demo: {entry['note']}. Source: {entry['source']} (PhysioNet, open data).")
        elif file is not None:
            signal, rate, info = read_upload(file, fs, comma, column)
            read.update(name=clean(Path(file.filename or "recording").stem) or "recording",
                        columns=info["columns_in_file"], warn=info["sampling_rate_source"] == "assumed, check it",
                        line=f"File read as: ECG column “{info['column']}” ({len(info['columns_in_file'])} in "
                             f"the file) · {rate:g} Hz ({info['sampling_rate_source']})"
                             f" · length {clock(len(signal) / rate)}")
        else:
            raise HTTPException(422, "send a file or the id of a demo recording")
        runs = {}
        for n, det in dets.items():
            res = analyze(det, signal, rate, target_per_hour=TARGET)
            runs[n] = (res, summarize(res))
        deep = dets.get("deep")
        if finding >= 0:
            found = runs[main][1].findings
            if finding > len(found):
                raise HTTPException(422, "there is no such finding")
            chosen = found[finding - 1] if finding else None
            return {"view": views.window_view(signal, rate, runs, main, chosen, window, start, method, deep)}
        out = views.build(signal, rate, runs, main, method, window, deep)
    how = views.label(main, method)
    read["settings"] = f"Method: {how} · " + (read["line"].split(": ", 1)[1] if read["line"]
                                              else f"Sampling rate: {rate:g} Hz")
    return {**out, "read": read}
