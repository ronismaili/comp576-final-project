"""Data inventory; MATLAB loading and clinical-label matching will be added here."""

from collections import Counter
from pathlib import Path


def count_recordings(data_dir: Path) -> dict[str, int]:
    """Count .mat files by relative parent folder without disclosing subject IDs.

    This is a file inventory, not a count of unique patients or valid recordings.
    It does not read or validate matrix contents.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
    counts = Counter(
        path.parent.relative_to(data_dir).as_posix()
        for path in data_dir.rglob("*.mat")
        if path.is_file()
    )
    return dict(sorted(counts.items()))
