from pathlib import Path

import numpy as np
import pandas as pd

def align_metadata(
    X: np.ndarray,
    sub_ids: list[str],
    demo_file: Path,
    selection_file: Path,
    trial: int,
    bsid=None
):
    demo = pd.read_csv(demo_file)
    selection = pd.read_csv(selection_file)

    selection = selection.rename(
        columns={"1=Used for training": "subject_id"}
    )

    trial_col = f"Trial{trial}"

    eligible = selection.loc[
        selection[trial_col] == 0, "subject_id"
    ]

    subjects = pd.DataFrame({
        "subject_id": sub_ids,
        "row_index": np.arange(len(sub_ids))
    })

    subjects = subjects[
        subjects["subject_id"].isin(eligible)
    ]

    matched = subjects.merge(
        demo.dropna(subset=["subject_id"]),
        on="subject_id",
        how="inner",
        validate="one_to_one"
    )

    if bsid is not None:
        matched = matched.merge(
            bsid,
            on="subject_id",
            how="left",
            validate="one_to_one"
        )

    X = X[matched["row_index"].to_numpy()]
    return X, matched

def load_bsid(file: Path):
    bsid = pd.read_csv(file)
    bsid.columns = bsid.columns.str.strip()

    bsid = bsid.rename(columns={
        "BSID": "subject_id",
        "Bayley Scales of Infant and Toddler Development": "subject_id"
    })
    
    return bsid