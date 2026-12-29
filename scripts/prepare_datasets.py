"""Unpack the bundled network examples without changing an existing dataset."""

import tempfile
from pathlib import Path
from zipfile import ZipFile


def prepare_datasets(directory: Path) -> Path:
    target = directory / "university_patent"
    if target.is_dir():
        return target
    archive = directory / "university_patent.zip"
    # Publish only a complete extraction. Interrupted setup can be retried.
    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(dir=directory) as tmp:
        for entry in bundle.infolist():
            parts = entry.filename.split("/")
            if parts[0] != target.name or ".." in parts or "\\" in entry.filename:
                raise ValueError(f"Unexpected dataset path: {entry.filename}")
        bundle.extractall(tmp)
        (Path(tmp) / target.name).rename(target)
    return target


if __name__ == "__main__":
    print(prepare_datasets(Path(__file__).resolve().parents[1] / "datasets" / "gephi"))
