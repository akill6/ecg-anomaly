"""Label-free helpers for autoencoder scores and latent codes (NumPy / pandas only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import per_record_normalize


def calibrate_by_record_median(score, records) -> np.ndarray:
    """score / median(score of the same record): puts patients on a common error scale."""
    df = pd.DataFrame({"s": np.asarray(score, dtype=float), "r": np.asarray(records)})
    med = df.groupby("r")["s"].transform("median")
    return (df.s / med.clip(lower=1e-12)).to_numpy()


def trim_mask(score, records, fraction: float) -> np.ndarray:
    """Keep mask: drop the ``fraction`` of beats with the largest score inside each record."""
    df = pd.DataFrame({"s": np.asarray(score, dtype=float), "r": np.asarray(records)})
    thr = df.groupby("r")["s"].transform(lambda s: s.quantile(1.0 - fraction))
    return (df.s <= thr).to_numpy()


def normalized_latent(codes: np.ndarray, records) -> pd.DataFrame:
    """Latent codes with each record's median / IQR removed (like the patient-abs features)."""
    cols = [f"z{i}" for i in range(codes.shape[1])]
    df = pd.DataFrame(codes, columns=cols)
    df.insert(0, "record", np.asarray(records))
    return per_record_normalize(df, cols)[cols]
