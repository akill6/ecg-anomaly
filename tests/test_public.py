"""The public site: what an upload may be, and what changes in the app."""
import io

import numpy as np
import pytest

from ecg_anomaly.demo.upload_check import check_length, check_upload


def npy(a, **kw):
    b = io.BytesIO()
    np.save(b, a, **kw)
    return b.getvalue()


@pytest.mark.parametrize("name,data", [
    ("a.csv", b"ecg\n1.0\n-2.5e-3\nnan\n3\n"),
    ("a.csv", "time;напряжение\n0;1,5\n1;1,7\n".encode()),
    ("a.txt", b"1,2\r\n3,4\r\n"),
    ("a.npy", npy(np.ones(100))),
    ("a.npy", npy(np.ones((100, 2), dtype="int16"))),
])
def test_accepted(name, data):
    check_upload(name, data)


@pytest.mark.parametrize("name,data", [
    ("a.exe", b"1\n2\n"),
    ("a", b"1\n2\n"),
    ("a.csv", b"MZ\x90\x00\x03\x00\x00\x00"),                       # a program
    ("a.csv", b"PK\x03\x04\x14\x00\x00\x00"),                       # an archive / office file
    ("a.csv", b"\x89PNG\r\n\x1a\n\x00"),                            # a picture
    ("a.csv", b"<html><script>alert(1)</script>\n<b>x</b>\n"),
    ("a.csv", b"ecg\n1\n=cmd|' /C calc'!A0\n"),                     # a spreadsheet formula
    ("a.csv", b"ecg\n1\n2\nDROP TABLE x\n"),
    ("a.csv", b""),
    ("a.csv", b"ecg\n"),
    ("a.csv", b"1," * 100000),
    ("a.csv", ",".join(["1"] * 100).encode()),
    ("a.npy", npy(np.array([{"a": 1}], dtype=object), allow_pickle=True)),
    ("a.npy", npy(np.ones(10, dtype=complex))),
    ("a.npy", npy(np.ones((2, 2, 2)))),
    ("a.npy", npy(np.ones(10)) + b"hidden"),
    ("a.npy", npy(np.ones(10)).replace(b"(10,)", b"(10000000000,)")),
    ("a.npy", b"not an array"),
])
def test_refused(name, data):
    with pytest.raises(ValueError):
        check_upload(name, data)


def test_too_big():
    with pytest.raises(ValueError, match="MB"):
        check_upload("a.csv", b"1\n" * 16_000_000)
    check_length(1_800_000, 250.0)
    for samples, fs in ((1_800_001, 250.0), (400_000, 50.0)):
        with pytest.raises(ValueError, match="too long"):
            check_length(samples, fs)


def test_public_app(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from tests._synth import ROOT, build_models, write_ecg

    monkeypatch.setenv("ECG_MODELS", str(build_models(tmp_path / "m")))
    monkeypatch.setenv("ECG_DEMO_DATA", str(tmp_path / "none"))
    monkeypatch.setenv("ECG_PUBLIC", "1")
    good = write_ecg(tmp_path / "good.csv")
    monkeypatch.setenv("ECG_PRELOAD", str(good))
    at = AppTest.from_file(str(ROOT / "scripts" / "app.py"), default_timeout=180).run()
    assert not at.exception and not at.error
    assert any("anonymised" in w.value for w in at.warning) and at.checkbox[0].value is False
    assert not any("not uploaded anywhere" in c.value for c in at.caption)
    at.button[[b.label for b in at.button].index("Prepare PDF report")].click().run()
    assert not at.exception and not at.error

    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"ecg\n1\n<script>x</script>\n" * 100)
    monkeypatch.setenv("ECG_PRELOAD", str(bad))
    at = AppTest.from_file(str(ROOT / "scripts" / "app.py"), default_timeout=180).run()
    assert not at.exception and "only numbers" in at.error[0].value


@pytest.mark.parametrize("text", [
    "a,b\n" + "1,2\n" * 300 + ",".join(["1"] * 900) + "\n",          # one wide line far down
    "1;2\n" * 300 + " ".join(["1"] * 200) + "\n",
    "1\n2\n" + ",".join(["1"] * 60) + "\n" + "1\n" * 200_000,          # many rows x many columns
])
def test_a_wide_line_cannot_blow_up_memory(text):
    with pytest.raises(ValueError):
        check_upload("x.csv", text.encode())
