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

def load_ic_folder(ic_folder: Path):
    features = []
    sub_ids = []

    mat_files = sorted(
        ic_folder.glob("Sub*.mat"),
        key=lambda p: int(p.stem[3:])
    )

    if not mat_files:
        raise ValueError(f"no subject files found in {ic_folder}")

    for file in mat_files:
        vector = extract_connectivity_vector(file)

        features.append(vector)
        sub_ids.append(file.stem)

    X = np.vstack(features)
    return X, sub_ids