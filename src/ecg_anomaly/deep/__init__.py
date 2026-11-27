"""Deep models. ``data`` and ``pca`` need only NumPy / scikit-learn; ``autoencoder`` needs PyTorch
(``pip install torch``) and is imported explicitly: ``from ecg_anomaly.deep.autoencoder import ...``.
"""

from .calibrate import calibrate_by_record_median, normalized_latent, trim_mask
from .data import build_inputs
from .pca import PCAScorer

__all__ = ["build_inputs", "PCAScorer", "calibrate_by_record_median", "normalized_latent",
           "trim_mask"]
