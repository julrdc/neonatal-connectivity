import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from src.connectivity import load_ics
from src.metadata import align_metadata, load_bsid
from src.models import reg_models, class_models
from src.evaluation import evaluate_model, perm_test
from src.connectivity import get_ics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials-dir", type=Path, required=True)
    parser.add_argument("--demo-file", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--max-ic", type=int, default=20)
    parser.add_argument("--bsid-file", type=Path, default=None)

    args = parser.parse_args()

    bsid = None
    if args.bsid_file is not None:
        bsid = load_bsid(args.bsid_file)

    results = []

    for trial in [1, 2]:
        ref_subs = {}
        trial_dir = args.trials_dir / f"Trial{trial}"
        ics = get_ics(trial_dir, args.max_ic)

        for folder in ics:
            ic_count = int(folder.name[2:])
            print(f"\nTRIAL {trial}, IC{ic_count}")
            X, sub_ids = load_ics(folder)

            X, metadata = align_metadata(
                X,
                sub_ids,
                args.demo_file,
                args.selection_file,
                trial=trial,
                bsid=bsid
            )

            tasks = [
                ("age", "regression", "age_weeks", reg_models()),
                ("sex", "classification", "sex", class_models())
            ]

            if bsid is not None:
                for outcome in ["Cognitive", "Language", "Motor"]:
                    tasks.append((
                        outcome.lower(),
                        "regression",
                        outcome,
                        reg_models()
                    ))

            for outcome, task, column, models in tasks:
                valid = metadata[column].notna().to_numpy()
                X_task = X[valid]
                y_task = metadata[column].to_numpy()[valid]
                task_ids = tuple(metadata.loc[valid, "subject_id"])

                if outcome not in ref_subs:
                    ref_subs[outcome] = task_ids

                elif task_ids != ref_subs[outcome]:
                    raise ValueError(
                        f"inconsistent subjects for {outcome} "
                        f"in TRIAL {trial}, IC{ic_count}"
                    )

                print(f"\n{outcome}: {len(y_task)} subjects")

                for name, model in models.items():
                    scores = evaluate_model(model, X_task, y_task, task)

                    results.append({
                        "trial": trial,
                        "ic_count": ic_count,
                        "outcome": outcome,
                        "model": name,
                        "n_subjects": X_task.shape[0],
                        "n_features": X_task.shape[1],
                        "mean_score": np.mean(scores),
                        "sd_score": np.std(scores)
                    })

                    print(
                        f"{outcome} / {name}: "
                        f"{np.mean(scores):.3f}"
                    )

    results_df = pd.DataFrame(results)
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        output_dir / "model_performance.csv",
        index=False
    )

if __name__ == "__main__":
    main()

"""
python3 run.py \
    --trials-dir "/Volumes/taba/DATA" \
    --demo-file "/Volumes/taba/INFO/demo-info.csv" \
    --selection-file "/Volumes/taba/INFO/selected-subjects.csv" \
    --max-ic 20 \
    --bsid-file "/Volumes/taba/INFO/bsid-scores.csv"
"""