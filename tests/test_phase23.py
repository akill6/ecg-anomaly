"""The second noise experiment: its self-check, the two-detector agreement and the verdicts."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "phase23", Path(__file__).resolve().parents[1] / "scripts" / "research" / "phase23_quality.py")
p23 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p23)


def test_selftest_passes():
    assert p23.selftest() == 0


def test_agreement_of_two_beat_lists():
    a = np.arange(10.0)
    assert p23.agreement(a, a + 0.1) == 1.0
    assert p23.agreement(a, a + 0.5) == 0.0
    assert p23.agreement(a, a[:5]) == 0.5
    assert p23.agreement(np.array([]), np.array([])) == 0.0


def test_a_noisy_start_does_not_blind_the_second_detector():
    t = np.arange(int(300 * p23.FS)) / p23.FS
    ecg = np.exp(-(((t % 0.8) - 0.3) / 0.012) ** 2)
    x = np.r_[np.random.default_rng(0).normal(0, 1.5, len(t) // 3), ecg]
    later = p23.features(x).query("start >= 110")
    assert later["agreement"].min() > 0.95


def _table(record, n, good=True):
    return pd.DataFrame({"record": record, "start": np.arange(n) * 10.0, "vf": False,
                         "sharpness": 18.0 if good else 3.0, "beat_corr": 0.97 if good else 0.2,
                         "log_kurtosis": 2.9 if good else 1.1, "agreement": 1.0 if good else 0.4,
                         "qrs_power": 0.7 if good else 0.3})


def test_warning_counts_stretches_and_ignores_tiny_ones():
    t = _table("a", 130)                       # two full stretches and one with 10 windows
    flag = np.zeros(130, dtype=bool)
    flag[:19] = True                           # 19 of 60 windows: just over 30 %
    flag[120:] = True
    w = p23.warned(t, flag, 30)
    assert w.tolist() == [True, False]


def test_verdicts(capsys):
    def noise():
        rows = []
        for s in ("em", "ma", "synthetic", "bw"):
            t = _table(s, 180, good=False).assign(source=s)
            t["part"] = np.where((t["start"] // 300) % 2 == 0, "tune", "test")
            rows.append(t)
        return pd.concat(rows, ignore_index=True)
    jitter = np.random.default_rng(0)

    def real(name, n_records=6):
        t = pd.concat([_table(f"{name}{i}", 180) for i in range(n_records)], ignore_index=True)
        t["agreement"] -= jitter.uniform(0, 0.05, len(t))
        return t.assign(label="N")
    sets = {n: real(n) for n in ("ds1", "ds2", "afdb", "nsrdb", "ltdb", "c17")}
    assert set(p23.judge(sets, noise()).values()) == {"PASS"}
    sets["ltdb"] = _table("bad", 180, good=False).assign(label="N")      # real ECG that looks like noise
    assert set(p23.judge(sets, noise()).values()) == {"FAIL"}
    del sets["ltdb"]
    res = p23.judge(sets, noise())
    assert all(v.startswith("INCOMPLETE") for v in res.values())
    capsys.readouterr()
