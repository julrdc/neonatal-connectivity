import argparse
from pathlib import Path
from src.connectivity import load_ic_folder

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials-dir", type=Path, required=True)
    args = parser.parse_args()

    ic_folder = args.trials_dir / "Trial1" / "IC10"

    X, subject_ids = load_ic_folder(ic_folder)

    print(f"# subjects: {X.shape[0]}")
    print(f"# features: {X.shape[1]}")
    print(f"feature matrix shape: {X.shape}")
    print(f"first five subs: {subject_ids[:5]}")

if __name__ == "__main__":
    main()