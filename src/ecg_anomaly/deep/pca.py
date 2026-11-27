"""PCA reconstruction-error baseline: the linear counterpart of the autoencoder.

If a convolutional autoencoder is no better than PCA with the same number of components, the
non-linearity is not buying anything. The input is flattened ``(C, L)`` windows.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from .data import beat_error


class PCAScorer:
    def __init__(self, n_components: int = 16, rr_weight: float = 1.0, seed: int = 0):
        self.n_components, self.rr_weight, self.seed = n_components, rr_weight, seed

    def fit(self, x: np.ndarray) -> "PCAScorer":
        self.pca_ = PCA(n_components=self.n_components, random_state=self.seed, svd_solver="full")
        self.pca_.fit(np.asarray(x, dtype=float).reshape(len(x), -1))
        return self

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        flat = np.asarray(x, dtype=float).reshape(len(x), -1)
        return self.pca_.inverse_transform(self.pca_.transform(flat)).reshape(np.shape(x))

    def score(self, x: np.ndarray) -> np.ndarray:
        return beat_error(x, self.reconstruct(x), self.rr_weight)
