"""Headless tests of the Streamlit app (streamlit.testing). Skipped when streamlit is not installed.

    pytest tests/test_app.py -q

They start scripts/app.py with a tiny synthetic detector and a synthetic ECG file (ECG_PRELOAD), click through
the controls and check that nothing raises. The browser-level check (real upload, PDF download) is
scripts/e2e_app.py.
"""
import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests._synth import ROOT, build_models, write_ecg  # noqa: E402
from ecg_anomaly.demo.io import parse_signal  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("app")
    return build_models(d / "models"), write_ecg(d / "test_ecg.csv")


def start(env, monkeypatch, preload=True):
    models, ecg = env
    monkeypatch.setenv("ECG_MODELS", str(models))
    monkeypatch.setenv("ECG_DEMO_DATA", str(models / "none"))
    if preload:
        monkeypatch.setenv("ECG_PRELOAD", str(ecg))
    else:
        monkeypatch.delenv("ECG_PRELOAD", raising=False)
    at = AppTest.from_file(str(ROOT / "scripts" / "app.py"), default_timeout=180)
    return at.run()


def texts(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [h.value for h in at.subheader] + [i.value for i in at.info])


def test_start_screen(env, monkeypatch):
    at = start(env, monkeypatch, preload=False)
    assert not at.exception
    assert "Find atypical beats" in texts(at)


def test_results_show_settings(env, monkeypatch):
    at = start(env, monkeypatch)
    assert not at.exception
    t = texts(at)
    assert "Settings used" in t and "DCT" in t and "per hour)" in t and "250 Hz" in t
    assert "Review recommended" in t or "No notable findings" in t


def test_changing_settings_updates_results(env, monkeypatch):
    at = start(env, monkeypatch)
    at.sidebar.selectbox[0].select("haar").run()
    assert not at.exception and "DWT Haar" in texts(at)
    assert not at.sidebar.slider                       # the threshold is fixed
    at.sidebar.number_input[0].set_value(500.0).run()
    assert not at.exception and "500 Hz" in texts(at)


def test_missing_detector_is_a_message_not_a_crash(env, monkeypatch):
    at = start(env, monkeypatch)
    at.sidebar.selectbox[0].select("db2").run()          # no detector_db2.pkl in the synthetic folder
    assert not at.exception and len(at.error) == 1 and "build_detector" in at.error[0].value


def test_findings_navigation_and_status(env, monkeypatch):
    at = start(env, monkeypatch)
    find_btns = [b for b in at.button if b.key and b.key.startswith("find")]
    assert find_btns, "no findings in the synthetic recording"
    n = len(find_btns)
    at.button(key="confirm").click().run()
    assert not at.exception and "Confirmed by the reader" in texts(at)
    at.button(key="next").click().run()
    assert not at.exception
    at.button(key="dismiss").click().run()
    assert not at.exception and "Marked not relevant" in texts(at)
    for _ in range(n + 1):                                  # full circle in both directions
        at.button(key="prev").click().run()
        assert not at.exception
    at.radio[0].set_value(60).run()
    assert not at.exception
    at.radio[0].set_value(10).run()
    assert not at.exception


def test_pdf_button(env, monkeypatch):
    at = start(env, monkeypatch)
    at.button(key="confirm").click().run()
    prep = [b for b in at.button if b.label == "Prepare PDF report"][0]
    prep.click().run()
    assert not at.exception
    assert at.session_state["report"][:4] == b"%PDF"


def test_demo_recordings_are_offered(env, monkeypatch, tmp_path):
    import json
    import numpy as np
    import pandas as pd
    models, ecg = env
    demo = tmp_path / "demo_data"
    demo.mkdir()
    np.save(demo / "d1.npy", pd.read_csv(ecg).iloc[:, 0].to_numpy("float32"))
    (demo / "index.json").write_text(json.dumps([{"id": "d1", "file": "d1.npy", "fs": 250.0, "title": "Demo one",
                                                  "note": "synthetic", "source": "test"}]))
    monkeypatch.setenv("ECG_MODELS", str(models))
    monkeypatch.setenv("ECG_DEMO_DATA", str(demo))
    monkeypatch.delenv("ECG_PRELOAD", raising=False)
    at = AppTest.from_file(str(ROOT / "scripts" / "app.py"), default_timeout=180).run()
    assert not at.exception and "Find atypical beats" in texts(at)           # nothing chosen yet: start screen
    at.sidebar.selectbox[0].select("d1").run()
    assert not at.exception
    t = texts(at)
    assert "Settings used" in t and ("Review recommended" in t or "No notable findings" in t)
    assert any("Demo: synthetic" in i.value for i in at.info)


def test_text_from_a_file_is_never_live(env, monkeypatch, tmp_path):
    header = '<img src="http://x.invalid/a.png"> ![m](http://x.invalid/b.png) $\\frac$ www.x.invalid'
    ecg = tmp_path / "evil.csv"
    ecg.write_text(header + "\n" + "\n".join(env[1].read_text().splitlines()[1:]))
    at = start((env[0], ecg), monkeypatch).run()
    assert not at.exception
    shown = [e.value for e in [*at.markdown, *at.info, *at.warning, *at.caption]]
    live = [v for v in shown if "<img" in v or "](" in v or "://x.invalid" in v or "$\\frac" in v]
    assert shown and not live
    at.button[[b.label for b in at.button].index("Prepare PDF report")].click().run()
    assert not at.exception


@pytest.mark.parametrize("sep", [";", "\t", " "])
def test_decimal_comma_columns(sep):
    """Commas that are decimal signs must not be taken for the column separator."""
    rows = [f"{i / 250:.3f}{sep}{np.sin(i / 9):.4f}".replace(".", ",") for i in range(1000)]
    table = parse_signal("a.csv", "\n".join([f"time{sep}ECG", *rows]).encode())
    assert list(table.columns) == ["time", "ECG"]
    assert abs(table["ECG"].iloc[10] - np.sin(10 / 9)) < 1e-3


@pytest.mark.parametrize("name,data", [("a.csv", b"ECG\n"), ("a.npy", b"not an array")])
def test_unreadable_file_message(name, data):
    with pytest.raises(ValueError) as e:
        parse_signal(name, data)
    assert "pickle" not in str(e.value) and "Length mismatch" not in str(e.value)
