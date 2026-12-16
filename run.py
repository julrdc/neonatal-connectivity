import argparse
from pathlib import Path
from src.connectivity import extract_connectivity_vector

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials-dir", type=Path, required=True)
    args = parser.parse_args()

    path = args.trials_dir / "Trial1" / "IC10" / "Sub1.mat"

    features = extract_connectivity_vector(path)

    print(f"# features: {len(features)}")
    print(f"connectivity vector: {features}")

if __name__ == "__main__":
    main()