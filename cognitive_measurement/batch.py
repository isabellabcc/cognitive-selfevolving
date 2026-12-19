"""Batch location and CSV contracts shared by preparation and calibration."""

import csv
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

from pipeline.common import PipelineError


def batch_directory(outputs_root: Path, batch_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", batch_id) or Path(batch_id).is_reserved():
        raise PipelineError("Use a single alphanumeric batch ID with optional '-' and '_'")
    return outputs_root.resolve() / "cognitive_measurement" / batch_id


@contextmanager
def new_directory(destination: Path):
    if destination.exists():
        raise PipelineError(f"Output already exists: {destination}")
    staging_parent = next(parent for parent in destination.parents if parent.is_dir())
    with tempfile.TemporaryDirectory(dir=staging_parent) as temporary:
        stage = Path(temporary) / "stage"
        stage.mkdir()
        yield stage
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise PipelineError(f"Output already exists: {destination}")
        stage.rename(destination)


def write_csv(path: Path, rows, fieldnames=None):
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with staged.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(staged, path)
