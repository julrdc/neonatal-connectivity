from pathlib import Path

import numpy as np
from scipy.io import loadmat

def extract_connectivity_vector(mat_path: Path) -> np.ndarray:
    data = loadmat(mat_path)
    ts = np.asarray(data["IC_TS"], dtype=float)

    if ts.ndim != 2 or min(ts.shape) < 2:
        raise ValueError("2D time-series matrix expected")

    if not np.isfinite(ts).all():
        raise ValueError("time series contains invalid values")

    if np.any(np.std(ts, axis=1) == 0):
        raise ValueError("time series contains constant components")

    corr = np.corrcoef(ts)
    upper = np.triu_indices_from(corr, k=1)

    return corr[upper]