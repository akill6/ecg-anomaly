"""The public web API: results, refused files and the size limit."""

from __future__ import annotations

import json
import base64
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from tests._synth import ROOT, build_models, write_ecg  # noqa: E402
from ecg_anomaly.web.api import app  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    build_models(out)
    return out


@pytest.fixture()
def client(models, monkeypatch):
    monkeypatch.setenv("ECG_MODELS", str(models))
    return TestClient(app)


@pytest.fixture(scope="module")
def ecg(tmp_path_factory):
    path = tmp_path_factory.mktemp("ecg") / "ecg.csv"
    write_ecg(path)
    return path.read_bytes()


def post(client, path, name, data, **form):
    return client.post(path, files={"file": (name, data)}, data=form)


def test_page_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and "ECG Anomaly Search" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/app.js").status_code == client.get("/style.css").status_code == 200
    h = client.get("/health").json()
    assert "dct" in h["methods"] and h["max_mb"] == 30


def test_analyze_and_report(client, ecg):
    r = post(client, "/analyze", "ecg.csv", ecg)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"]["level"] in ("review", "none")
    assert body["read"]["sampling_rate_hz"] > 0 and body["episodes_total"] >= len(body["episodes"])
    assert r.headers["cache-control"] == "no-store"
    pdf = post(client, "/report", "ecg.csv", ecg)
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")


@pytest.mark.parametrize("name,data", [("a.csv", b""), ("a.csv", b"hello\nworld\n"), ("a.exe", b"1\n2\n"),
                                       ("a.npy", b"nothing"), ("a.csv", b"1\n2\n3\n"),
                                       ("a.csv", bytes(range(256)) * 20)])
def test_bad_files_are_refused(client, name, data):
    r = post(client, "/analyze", name, data)
    assert r.status_code == 422, r.text
    assert "Traceback" not in r.text and "pickle" not in r.text


@pytest.mark.parametrize("form", [{"method": "../x"}, {"detector": "other"}, {"comma": "x"}, {"fs": "1"}])
def test_bad_settings_are_refused(client, ecg, form):
    assert post(client, "/analyze", "ecg.csv", ecg, **form).status_code == 422


def test_too_large_is_refused_before_reading(client, monkeypatch):
    monkeypatch.setenv("ECG_MAX_MB", "0.1")
    assert post(client, "/analyze", "a.csv", b"1\n" * 200_000).status_code == 413


def test_vercel_folder(models, tmp_path):
    from make_vercel import build

    out = build(tmp_path / "v", models)
    assert (out / "app.py").exists() and (out / "src" / "ecg_anomaly" / "web" / "static" / "app.js").exists()
    pins = (out / "requirements.txt").read_text()
    assert "scikit-learn==" in pins and "streamlit" not in pins and "torch" not in pins
    assert not list(out.rglob("*.csv"))
    # pyarrow is too big for the server, so the copied detectors must not need it
    assert all(b"pyarrow" not in f.read_bytes() for f in (out / "models").glob("*.pkl"))


# ---------------------------------------------------------------- what the web page uses
@pytest.fixture
def demo(tmp_path, monkeypatch):
    t = np.arange(0, 120, 1 / 250)
    sig = sum(np.exp(-((t - c) / 0.02) ** 2) for c in np.arange(0.5, 119.5, 0.8))
    np.save(tmp_path / "d.npy", sig)
    (tmp_path / "index.json").write_text(json.dumps(
        [{"id": "d1", "title": "Demo one", "note": "made up", "source": "test", "file": "d.npy", "fs": 250}]))
    monkeypatch.setenv("ECG_DEMO_DATA", str(tmp_path))
    return "d1"


def test_page_view_of_a_demo_and_of_one_window(client, demo):
    assert client.get("/demos").json()["demos"] == [{"id": "d1", "title": "Demo one"}]
    r = client.post("/view", data={"demo": demo})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["read"]["name"] == "Demo one" and body["overviews"] and body["views"]
    first = next(iter(body["views"].values()))
    assert base64.b64decode(first["main"]).startswith(b"\x89PNG")
    one = client.post("/view", data={"demo": demo, "finding": 0, "window": 10, "start": 30})
    assert one.status_code == 200 and one.json()["view"]["start"] == 30


@pytest.mark.parametrize("data", [{}, {"demo": "../index"}, {"demo": "d1", "window": 7},
                                  {"demo": "d1", "detector": "x"}, {"demo": "d1", "finding": 999},
                                  {"demo": "d1", "start": "nan"}])
def test_page_view_refuses_bad_requests(client, demo, data):
    assert client.post("/view", data=data).status_code == 422


def test_report_of_a_demo_with_review_marks(client, demo):
    r = client.post("/report", data={"demo": demo, "marks": '{"1": "confirmed"}'})
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert client.post("/report", data={"demo": demo, "marks": "[1]"}).status_code == 422
