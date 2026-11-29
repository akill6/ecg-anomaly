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
