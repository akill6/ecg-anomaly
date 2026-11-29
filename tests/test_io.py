import io

import numpy as np
import pytest
from ecg_anomaly.demo.io import parse_signal


def test_plain_one_column():
    df = parse_signal("a.csv", b"\n".join(str(i / 10).encode() for i in range(50)))
    assert df.shape == (50, 1) and df.iloc[3, 0] == pytest.approx(0.3)


def test_header_and_two_columns():
    rows = ["time,MLII"] + [f"{i / 250},{np.sin(i):.4f}" for i in range(100)]
    df = parse_signal("b.csv", "\n".join(rows).encode())
    assert list(df.columns) == ["time", "MLII"] and len(df) == 100


def test_semicolon_decimal_comma():
    rows = [f"{i};{i / 7:.3f}".replace(".", ",") for i in range(60)]
    df = parse_signal("c.csv", "\n".join(rows).encode())
    assert df.shape == (60, 2) and df.iloc[7, 1] == pytest.approx(1.0)


def test_npy_and_errors():
    b = io.BytesIO()
    np.save(b, np.arange(40.0))
    assert parse_signal("d.npy", b.getvalue()).shape == (40, 1)
    with pytest.raises(ValueError):
        parse_signal("e.csv", b"")
    with pytest.raises(ValueError):
        parse_signal("f.csv", b"a,b\nx,y\nz,w\n")
