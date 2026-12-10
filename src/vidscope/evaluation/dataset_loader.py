"""Offline versioned JSON dataset loader and validator for VIDSCOPE AI evaluation."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from vidscope.evaluation.models import (
    DatasetLoadError,
    DatasetValidationError,
    EvaluationDataset,
)


class DatasetVersionInfo(BaseModel):
    """Lightweight metadata summary for a validated benchmark dataset file."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    version: str
    description: str
    created_at: datetime
    example_count: int
    categories: dict[str, int]
    annotation_statuses: dict[str, int]


def _resolve_existing_file(path: str | Path) -> Path:
    if isinstance(path, bool) or not isinstance(path, (str, Path)):
        raise DatasetLoadError(f"Dataset path must be a string or Path, got {type(path).__name__}.")
    raw_str = str(path).strip()
    if not raw_str:
        raise DatasetLoadError("Dataset path must not be empty.")
    file_path = Path(raw_str)
    if not file_path.exists():
        raise DatasetLoadError(f"Evaluation dataset file not found: {file_path}")
    if not file_path.is_file():
        raise DatasetLoadError(f"Evaluation dataset path is not a file: {file_path}")
    return file_path


def _check_raw_duplicate_example_ids(payload: dict[str, Any]) -> None:
    examples = payload.get("examples")
    if not isinstance(examples, list):
        return
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in examples:
        if isinstance(item, dict):
            raw_id = item.get("example_id")
            if isinstance(raw_id, str):
                cleaned = raw_id.strip()
                if cleaned in seen and cleaned not in duplicates:
                    duplicates.append(cleaned)
                seen.add(cleaned)
    if duplicates:
        raise DatasetValidationError(
            f"Evaluation dataset contains duplicate example_id value(s): {', '.join(duplicates)}."
        )


def load_dataset(path: str | Path) -> EvaluationDataset:
    """Load and strictly validate a versioned JSON evaluation dataset without external I/O."""
    file_path = _resolve_existing_file(path)

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetLoadError(
            f"Failed to read evaluation dataset '{file_path}': {exc}"
        ) from exc

    if not raw_text.strip():
        raise DatasetValidationError(f"Evaluation dataset file is empty: {file_path}")

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DatasetLoadError(
            f"Malformed JSON in evaluation dataset '{file_path}' "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise DatasetValidationError(
            f"Evaluation dataset '{file_path}' must contain a JSON object at top level, "
            f"got {type(payload).__name__}."
        )

    _check_raw_duplicate_example_ids(payload)

    try:
        return EvaluationDataset.model_validate(payload)
    except ValidationError as exc:
        first_err = exc.errors()[0] if exc.errors() else {"loc": (), "msg": str(exc)}
        loc = ".".join(str(part) for part in first_err.get("loc", ())) or "root"
        msg = first_err.get("msg", str(exc))
        raise DatasetValidationError(
            f"Evaluation dataset validation failed ({exc.error_count()} error(s)) at '{loc}': {msg}"
        ) from exc


def inspect_dataset_version(path: str | Path) -> DatasetVersionInfo:
    """Inspect version, counts, category distribution, and annotation status of a dataset."""
    dataset = load_dataset(path)
    category_counts = Counter(ex.category.value for ex in dataset.examples)
    status_counts = Counter(ex.annotation_status.value for ex in dataset.examples)
    return DatasetVersionInfo(
        dataset_id=dataset.dataset_id,
        version=dataset.version,
        description=dataset.description,
        created_at=dataset.created_at,
        example_count=len(dataset.examples),
        categories=dict(sorted(category_counts.items())),
        annotation_statuses=dict(sorted(status_counts.items())),
    )


__all__ = [
    "DatasetVersionInfo",
    "inspect_dataset_version",
    "load_dataset",
]
