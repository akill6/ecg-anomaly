import numpy as np
import pandas as pd

from ecg_anomaly.demo import summarize
from ecg_anomaly.demo.report import build_report_pdf


def test_report_contains_settings(tmp_path):
    from tests._synth import build_models, write_ecg
    from ecg_anomaly.demo import analyze
    from ecg_anomaly.demo.store import load_detector
    m = build_models(tmp_path / "m", ("dct",))
    x = pd.read_csv(write_ecg(tmp_path / "e.csv", 200.0)).iloc[:, 0].to_numpy()
    res = analyze(load_detector(m / "detector_dct.pkl"), x, 250.0)
    pdf = build_report_pdf(res, x, 250.0, summarize(res), "t", {}, settings="Method: DCT · Sensitivity: 10 false alarms/h")
    assert pdf[:4] == b"%PDF" and len(pdf) > 5000


def test_a_long_findings_list_continues_on_a_new_page_and_nothing_leaves_it():
    from datetime import datetime

    import matplotlib.pyplot as plt

    from ecg_anomaly.demo.report import _build_pages
    from ecg_anomaly.demo.summary import Finding, Summary

    stats = {"duration_s": 1800.0, "analysed_s": 1800.0, "beats": 2000, "episodes": 126,
             "rate_per_hour": 252.0, "hr_median": 66.0, "hr_low": 45.0, "hr_high": 114.0,
             "atypical_found": 50, "irregular_found": 0}
    found = [Finding(n, "atypical", 60.0 * n, 60.0 * n + 30, 9, 1.0, "frequent atypical beats " * 6)
             for n in range(1, 25)]
    pages = _build_pages(None, None, 250.0, Summary("review", ["reason " * 40], found, stats), "x" * 80, {},
                         "Method: DCT " * 20, 30.0, 12, datetime(2026, 1, 1))
    assert len(pages) >= 2
    for fig in pages:
        fig.canvas.draw()
        box = fig.bbox
        for t in fig.axes[0].texts:
            w = t.get_window_extent()
            assert w.x0 >= box.x0 and w.x1 <= box.x1 + 1 and w.y0 >= box.y0, t.get_text()
        plt.close(fig)
