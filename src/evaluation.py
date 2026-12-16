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
        scoring=scoring,
        error_score="raise"
    )

    return scores


def perm_test(model, X, y, task, n_permutations=100, random_state=42):
    rng = np.random.default_rng(random_state)

    observed_scores = evaluate_model(model, X, y, task)
    observed_mean = np.mean(observed_scores)

    perm_scores = []

    for _ in range(n_permutations):
        y_perm = rng.permutation(y)
        scores = evaluate_model(model, X, y_perm, task)
        perm_scores.append(np.mean(scores))

    perm_scores = np.array(perm_scores)
    p_value = (np.sum(perm_scores >= observed_mean) + 1) / (n_permutations + 1)
    return observed_mean, perm_scores, p_value