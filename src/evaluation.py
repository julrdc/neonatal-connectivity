import numpy as np

from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score
)

def evaluate_model(model, X, y, task, n_splits=5):
    if task == "regression":
        cv = KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )
        scoring = "r2"

    elif task == "classification":
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )
        scoring = "accuracy"

    else:
        raise ValueError(f"Unknown task: {task}")

    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring=scoring
    )

    return scores