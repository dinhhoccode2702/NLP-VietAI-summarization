from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset

DOCUMENT_COLUMN_CANDIDATES = ("article", "content", "document", "text", "body")
SUMMARY_COLUMN_CANDIDATES = ("summary", "abstract", "description", "title")


def _find_split(dataset: DatasetDict, names: tuple[str, ...]) -> Dataset | None:
    for name in names:
        if name in dataset:
            return dataset[name]
    return None


def _split_dataset(dataset: Dataset, test_size: float, seed: int) -> tuple[Dataset, Dataset]:
    if len(dataset) < 2:
        return dataset, dataset

    test_count = max(1, min(len(dataset) - 1, round(len(dataset) * test_size)))
    split = dataset.train_test_split(test_size=test_count, seed=seed)
    return split["train"], split["test"]


def _select_subset(dataset: Dataset, subset_size: int | None, seed: int) -> Dataset:
    if subset_size is None or subset_size <= 0 or subset_size >= len(dataset):
        return dataset.shuffle(seed=seed)

    return dataset.shuffle(seed=seed).select(range(subset_size))


def _normalize_splits(raw_dataset: DatasetDict, seed: int) -> DatasetDict:
    train_dataset = _find_split(raw_dataset, ("train",))

    if train_dataset is None:
        first_split_name = next(iter(raw_dataset.keys()))
        train_dataset = raw_dataset[first_split_name]

    validation_dataset = _find_split(raw_dataset, ("validation", "valid", "dev"))
    test_dataset = _find_split(raw_dataset, ("test",))

    if validation_dataset is None and test_dataset is None:
        train_dataset, temp_dataset = _split_dataset(train_dataset, test_size=0.2, seed=seed)
        validation_dataset, test_dataset = _split_dataset(temp_dataset, test_size=0.5, seed=seed)
    elif validation_dataset is None:
        train_dataset, validation_dataset = _split_dataset(
            train_dataset,
            test_size=0.1,
            seed=seed,
        )
    elif test_dataset is None:
        if len(validation_dataset) >= 2:
            validation_dataset, test_dataset = _split_dataset(
                validation_dataset,
                test_size=0.5,
                seed=seed,
            )
        else:
            train_dataset, test_dataset = _split_dataset(train_dataset, test_size=0.1, seed=seed)

    return DatasetDict(
        {
            "train": train_dataset,
            "validation": validation_dataset,
            "test": test_dataset,
        }
    )


def load_summarization_dataset(
    dataset_name: str,
    train_subset_size: int | None = None,
    eval_subset_size: int | None = None,
    test_subset_size: int | None = None,
    seed: int = 42,
) -> DatasetDict:
    raw_dataset = load_dataset(dataset_name)

    if not isinstance(raw_dataset, DatasetDict):
        raw_dataset = DatasetDict({"train": raw_dataset})

    dataset = _normalize_splits(raw_dataset, seed=seed)
    return DatasetDict(
        {
            "train": _select_subset(dataset["train"], train_subset_size, seed),
            "validation": _select_subset(dataset["validation"], eval_subset_size, seed),
            "test": _select_subset(dataset["test"], test_subset_size, seed),
        }
    )


def _validate_column(columns: list[str], column_name: str, column_role: str) -> str:
    if column_name not in columns:
        raise ValueError(
            f"Column '{column_name}' for {column_role} does not exist. "
            f"Available columns: {columns}"
        )
    return column_name


def _detect_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def detect_text_columns(
    dataset_split: Dataset | Mapping[str, Any],
    document_column: str | None = None,
    summary_column: str | None = None,
) -> tuple[str, str]:
    columns = list(dataset_split.column_names)  # type: ignore[attr-defined]

    detected_document_column = (
        _validate_column(columns, document_column, "document")
        if document_column
        else _detect_column(columns, DOCUMENT_COLUMN_CANDIDATES)
    )
    detected_summary_column = (
        _validate_column(columns, summary_column, "summary")
        if summary_column
        else _detect_column(columns, SUMMARY_COLUMN_CANDIDATES)
    )

    missing = []
    if detected_document_column is None:
        missing.append("document")
    if detected_summary_column is None:
        missing.append("summary")

    if missing:
        raise ValueError(
            "Could not automatically detect "
            f"{', '.join(missing)} column(s). Available columns: {columns}. "
            "Please pass --document_column and --summary_column explicitly."
        )

    return detected_document_column, detected_summary_column


def _shorten_text(value: Any, max_chars: int) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def preview_samples(
    dataset_split: Dataset,
    document_column: str,
    summary_column: str,
    num_samples: int = 3,
) -> None:
    print("\nSample preview:")
    for index, sample in enumerate(dataset_split.select(range(min(num_samples, len(dataset_split))))):
        document = _shorten_text(sample[document_column], 500)
        summary = _shorten_text(sample[summary_column], 300)
        print(f"\n[{index + 1}] Document: {document}")
        print(f"[{index + 1}] Summary: {summary}")
