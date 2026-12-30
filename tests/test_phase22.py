"""The noise experiment script: its own check, the threshold choice and the verdict."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "phase22", Path(__file__).resolve().parents[1] / "scripts" / "research" / "phase22_noise.py")
p22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p22)


def test_selftest_passes():
    assert p22.selftest() == 0


def test_thresholds_lose_at_most_one_percent_of_the_tuning_ecg():
    rng = np.random.default_rng(0)
    ecg = pd.DataFrame({"sharpness": rng.uniform(3, 25, 5000), "beat_corr": rng.uniform(0.4, 1.0, 5000)})
    noise = pd.DataFrame({"sharpness": rng.uniform(1.5, 4, 500), "beat_corr": rng.uniform(0.0, 0.5, 500)})
    for rule in p22.choose(ecg, noise).values():
        assert p22.flags(ecg, rule).mean() <= p22.MAX_LOSS


def test_a_rule_that_loses_real_ecg_is_reported_as_fail(capsys):
    def table(k, c, n=200):
        return pd.DataFrame({"start": np.arange(n) * 10.0, "sharpness": k, "beat_corr": c, "vf": False})
    noise = pd.concat([table(3.0, 0.1).assign(source=s, part=p)
                       for s in ("em", "ma", "synthetic") for p in ("tune", "test")])
    good = table(18.0, 0.97)
    p22.judge({"ds1": good, "ds2": good, "afdb": good, "nsrdb": good}, noise)
    assert capsys.readouterr().out.count("RESULT: PASS") == 3
    p22.judge({"ds1": good, "ds2": table(2.5, 0.05), "afdb": good, "nsrdb": good}, noise)
    out = capsys.readouterr().out
    assert "RESULT: FAIL" in out and "RESULT: PASS" not in out
