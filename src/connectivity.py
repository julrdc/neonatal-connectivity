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

def load_ics(folder: Path):
    features = []
    sub_ids = []

    mat_files = sorted(folder.glob("Sub*.mat"), key=lambda p: int(p.stem[3:]))

    if not mat_files:
        raise ValueError(f"no subject files found in {folder}")

    for file in mat_files:
        vector = extract_connectivity_vector(file)

        features.append(vector)
        sub_ids.append(file.stem)

    X = np.vstack(features)
    return X, sub_ids

def get_ics(trial_dir: Path, max_ic: int):
    folders = [
        folder
        for folder in trial_dir.iterdir()
        if folder.is_dir()
        and folder.name.startswith("IC")
        and folder.name[2:].isdigit()
        and int(folder.name[2:]) <= max_ic
    ]

    return sorted(folders, key=lambda folder: int(folder.name[2:]))