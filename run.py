import argparse
import numpy as np
from pathlib import Path
from src.connectivity import load_ic_folder
from src.metadata import align_metadata
from src.models import reg_models, class_models
from src.evaluation import evaluate_model
from src.evaluation import perm_test

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials-dir", type=Path, required=True)
    parser.add_argument("--demo-file", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, required=True)
    args = parser.parse_args()

    ic_folder = args.trials_dir / "Trial1" / "IC10"

    X, sub_ids = load_ic_folder(ic_folder)

    print(f"# subjects: {X.shape[0]}")
    print(f"# features: {X.shape[1]}")
    print(f"feature matrix shape: {X.shape}")
    print(f"first five subs: {sub_ids[:5]}")

    X, metadata = align_metadata(
        X,
        sub_ids,
        args.demo_file,
        args.selection_file,
        trial=1
    )

    y_age = metadata["age_weeks"].to_numpy()
    y_sex = metadata["sex"].to_numpy()

    print(f"X shape: {X.shape}")
    print(f"age vector shape: {y_age.shape}")
    print(f"sex vector shape: {y_sex.shape}")

    print("\nAGE:")

    for name, model in reg_models().items():
        scores = evaluate_model(
            model, X, y_age, task="regression"
        )

        print(
            f"{name}: mean r-squared = {np.mean(scores):.3f}, "
            f"SD = {np.std(scores):.3f}"
        )

    print("\nSEX:")

    for name, model in class_models().items():
        scores = evaluate_model(
            model, X, y_sex, task="classification"
        )

        print(
            f"{name}: mean accuracy = {np.mean(scores):.3f}, "
            f"SD = {np.std(scores):.3f}"
        )

    svm = class_models()["svm"]

    observed, perm_scores, p_value = perm_test(
        svm,
        X,
        y_sex,
        task="classification",
        n_permutations=100
    )

    print("\nSVM PERMUTATION TEST")
    print(f"observed accuracy: {observed:.3f}")
    print(f"mean null accuracy: {np.mean(perm_scores):.3f}")
    print(f"empirical p-val: {p_value:.3f}")

if __name__ == "__main__":
    main()

"""
python3 run.py \
    --trials-dir "/Volumes/taba/DATA" \
    --demo-file "/Volumes/taba/INFO/demo-info.csv" \
    --selection-file "/Volumes/taba/INFO/selected-subjects.csv"
"""