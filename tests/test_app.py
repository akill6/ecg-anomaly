"""Headless tests of the Streamlit app (streamlit.testing). Skipped when streamlit is not installed.

    pytest tests/test_app.py -q

They start scripts/app.py with a tiny synthetic detector and a synthetic ECG file (ECG_PRELOAD), click through
the controls and check that nothing raises. The browser-level check (real upload, PDF download) is
scripts/e2e_app.py.
"""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests._synth import ROOT, build_models, write_ecg  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("app")
    return build_models(d / "models"), write_ecg(d / "test_ecg.csv")


def start(env, monkeypatch, preload=True):
    models, ecg = env
    monkeypatch.setenv("ECG_MODELS", str(models))
    monkeypatch.setenv("ECG_DEMO_DIR", str(models / "none"))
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
    assert "Settings used" in t and "DCT" in t and "10 false alarms/h" in t and "250 Hz" in t
    assert "Review recommended" in t or "No notable findings" in t


def test_changing_settings_updates_results(env, monkeypatch):
    at = start(env, monkeypatch)
    at.sidebar.selectbox[0].select("haar").run()
    assert not at.exception and "DWT Haar" in texts(at)
    at.sidebar.slider[0].set_value(5).run()
    assert not at.exception and "5 false alarms/h" in texts(at)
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
