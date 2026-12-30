"""End-to-end test of the app in a real browser (Playwright): upload, settings, findings, PDF.

    pip install playwright; python -m playwright install chromium
    pip install streamlit
    python scripts/e2e_app.py                 # synthetic detector + synthetic ECG, no real data needed
    python scripts/e2e_app.py --headed        # watch the browser work
    python scripts/e2e_app.py --models models --file my.csv    # your detectors and a file of your own

Starts the app itself, clicks through it like a user and reports every step as PASS/FAIL. A step fails when
an expected text is missing, an error box (st.exception) appears, or the browser console reports an error.
Screenshots go to e2e_out/. Exit code 1 if anything failed.
"""

import argparse
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "e2e_out"
fails: list[str] = []


def step(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        fails.append(name)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--headed", action="store_true")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    tmp = Path(tempfile.mkdtemp())
    if a.models:
        models, ecg = Path(a.models), Path(a.file) if a.file else None
    else:
        from tests._synth import build_models
        models = build_models(tmp / "models")
        ecg = None
    if ecg is None:
        from tests._synth import write_ecg
        ecg = write_ecg(tmp / "e2e_ecg.csv")
    OUT.mkdir(exist_ok=True)

    port = free_port()
    env = {**os.environ, "ECG_MODELS": str(models), "ECG_DEMO_DATA": str(tmp / "none")}
    env.pop("ECG_PRELOAD", None)
    srv = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "scripts" / "app.py"),
                            "--server.headless", "true", "--server.port", str(port),
                            "--browser.gatherUsageStats", "false"], env=env, cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(90):
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=1)
                break
            except Exception:
                time.sleep(1)
        else:
            step("server starts", False, "no health response in 90 s")
            return
        step("server starts", True)

        with sync_playwright() as p:
            br = p.chromium.launch(headless=not a.headed)
            page = br.new_context(accept_downloads=True, viewport={"width": 1500, "height": 1000}).new_page()
            console: list[str] = []
            page.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
            page.on("console", lambda m: console.append(f"{m.text} [{m.location.get('url', '')}]")
                    if m.type == "error" else None)
            page.set_default_timeout(120_000)

            def no_exception(label: str) -> None:
                n = page.locator('[data-testid="stException"]').count() + page.locator('[data-testid="stAlert"]:has-text("Traceback")').count()
                step(f"{label}: no error box", n == 0, f"{n} error boxes" if n else "")

            def shot(name: str) -> None:
                try:
                    page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
                except OSError as e:                         # e.g. the old picture is open in a viewer
                    print(f"      (screenshot {name} not saved: {e})")

            def pictures_shown(label: str) -> None:            # every chart on the page really loaded
                js = "() => [...document.images].filter(i => i.src.includes('/media/'))" \
                     ".map(i => i.complete && i.naturalWidth > 0)"
                for _ in range(40):
                    state = page.evaluate(js)
                    if state and all(state):
                        break
                    page.wait_for_timeout(500)
                step(f"{label}: charts are shown", bool(state) and all(state), f"{sum(state)} of {len(state)}")

            page.goto(url)
            page.get_by_text("Find atypical beats in a long ECG").wait_for()
            step("start screen", True)
            no_exception("start screen")
            shot("1_start")

            page.locator('input[type="file"]').set_input_files(str(ecg))
            page.get_by_text("Settings used").wait_for()
            body = page.inner_text("body")
            step("verdict banner shown", "Review recommended" in body or "No notable findings" in body)
            step("settings shown in results", "Method: DCT" in body and "per hour)" in body and "File read as" in body and "250 Hz" in body)
            no_exception("after upload")
            pictures_shown("results")
            shot("2_results")

            n_find = page.get_by_role("button").filter(has_text=re.compile("Atypical beats|Irregular rhythm")).count()
            step("findings listed", n_find > 0, f"{n_find} findings")

            page.get_by_role("button", name="Confirm").click()
            page.get_by_text("Confirmed by the reader").first.wait_for()
            step("Confirm sets the status", True)
            page.get_by_role("button", name="Next").click()
            page.wait_for_timeout(1500)
            page.get_by_role("button", name="Not relevant").click()
            page.get_by_text("Marked not relevant").first.wait_for()
            step("Not relevant sets the status", True)
            for _ in range(max(n_find, 1) + 1):
                page.get_by_role("button", name="Previous").click()
                page.wait_for_timeout(800)
            no_exception("navigation")
            for w in ("60 s", "10 s", "30 s"):
                page.get_by_text(w, exact=True).click()
                page.wait_for_timeout(1200)
            no_exception("window sizes")
            pictures_shown("after clicks")
            shot("3_after_clicks")

            def settle() -> None:                              # wait until Streamlit has finished rerunning
                page.wait_for_timeout(500)
                try:
                    page.locator('[data-testid="stStatusWidget"]').wait_for(state="detached", timeout=60_000)
                except Exception:
                    pass
                page.wait_for_timeout(500)

            settle()
            side = page.locator('[data-testid="stSidebar"]')
            if not side.get_by_text("Sampling rate").is_visible():
                page.get_by_text("Advanced settings").click()
            side.get_by_text("Sampling rate").wait_for()
            for attempt in range(4):                           # the list sometimes does not open on the first click
                settle()
                side.get_by_role("combobox").first.click()
                try:
                    page.get_by_role("option", name="DWT Haar").click(timeout=8000)
                    break
                except Exception:
                    page.keyboard.press("Escape")
            else:
                raise RuntimeError("the Method list never offered DWT Haar (4 attempts)")
            page.get_by_text("Method: DWT Haar").first.wait_for()
            step("changing the method updates the settings line", True)
            no_exception("method change")
            pictures_shown("haar")
            shot("4_haar")

            page.get_by_text("All alarm episodes (").click()
            with page.expect_download() as d:
                page.get_by_role("button", name="Download episodes (CSV)").click()
            csv = Path(d.value.path()).read_text()
            step("episodes CSV downloads", csv.startswith("start,end,duration"), csv.splitlines()[0][:40])

            page.get_by_role("button", name="Prepare PDF report").click()
            with page.expect_download() as d:
                page.get_by_role("button", name="Download the PDF report").click()
            pdf = Path(d.value.path()).read_bytes()
            step("PDF report downloads", pdf[:4] == b"%PDF" and len(pdf) > 5000, f"{len(pdf) / 1e3:.0f} KB")
            (OUT / "report.pdf").write_bytes(pdf)
            no_exception("report")
            pictures_shown("end")
            shot("5_end")

            # a wrong file must give a message, not a crash
            bad = tmp / "bad.csv"
            bad.write_text("a,b\nx,y\nz,w\n")
            page.locator('input[type="file"]').set_input_files(str(bad))
            page.wait_for_timeout(4000)
            no_exception("bad file")
            step("bad file gives a readable message", page.locator('[data-testid="stAlert"]').count() > 0)
            shot("6_bad_file")

            # A chart replaced during a rerun can be gone before the browser fetched it (404 on /media/).
            # That is only noise when the charts on the page are shown, which is checked above.
            old = [c for c in console if "/media/" in c]
            if old:
                print(f"      (ignored {len(old)} messages about replaced chart pictures)")
            real = [c for c in console if "/media/" not in c and "favicon" not in c.lower()
                    and "manifest" not in c.lower()]
            step("browser console has no errors", not real, "; ".join(real[:3]))
            br.close()
    except Exception as e:                                  # a crash of the script itself is a FAIL, never a pass
        step("script finished all steps", False, f"{type(e).__name__}: {str(e)[:600]}")
    finally:
        srv.terminate()
        try:
            log = srv.communicate(timeout=10)[0]
        except Exception:
            log = ""
        noise = ("ConnectionResetError", "WinError 10054", "WinError 10053", "Traceback (most recent call last)")   # the browser closing its socket at exit
        lines = log.splitlines()
        bad = [ln for i, ln in enumerate(lines) if ("Traceback" in ln or "Error" in ln) and not any(n in ln for n in noise)]
        real_tb = [i for i, ln in enumerate(lines) if "Traceback" in ln and not any("ConnectionReset" in x or "10054" in x for x in lines[i:i + 40])]
        bad += [lines[i] for i in real_tb]
        step("server log has no tracebacks", not bad, "; ".join(bad[:3]))
        print(f"\n{'ALL PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}  (screenshots in {OUT})")
        sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
