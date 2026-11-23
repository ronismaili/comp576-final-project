"""Print an aggregate inventory without reading or printing patient records."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Permit this lightweight command before installing the project package.
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from brain_embeddings.data import count_recordings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "data", help="Root containing VCI/ and MCI/"
    )
    args = parser.parse_args()
    try:
        counts = count_recordings(args.data_dir)
    except FileNotFoundError as error:
        parser.error(str(error))
    print("Cohort / site / session | .mat recordings")
    for group, count in counts.items():
        print(f"{group}: {count}")
    print(f"Total recordings: {sum(counts.values())}")
    print("Counts refer to files, not unique subjects or validated matrices.")


if __name__ == "__main__":
    main()
