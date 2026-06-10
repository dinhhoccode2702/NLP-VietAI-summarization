from __future__ import annotations

from collections.abc import Mapping
import logging
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset

LOGGER = logging.getLogger(__name__)

DOCUMENT_COLUMN_CANDIDATES = (
    "article",
    "content",
    "document",
    "text",
    "body",
    "input",
    "source",
)
SUMMARY_COLUMN_CANDIDATES = (
    "summary",
    "abstract",
    "description",
    "title",
    "headline",
    "target",
)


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


def _select_subset(
    dataset: Dataset,
    subset_size: int | None,
    seed: int,
    *,
    shuffle: bool = True,
) -> Dataset:
    source = dataset.shuffle(seed=seed) if shuffle else dataset

    if subset_size is None or subset_size <= 0 or subset_size >= len(dataset):
        return source

    return source.select(range(subset_size))


def _get_loader_name(file_path: str) -> str:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in {".json", ".jsonl"}:
        return "json"
    if suffix == ".parquet":
        return "parquet"
    raise ValueError(f"Unsupported data file format: {suffix}")


def _normalize_hf_splits(raw_dataset: DatasetDict, seed: int) -> DatasetDict:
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


def _normalize_local_file_splits(raw_dataset: DatasetDict, seed: int) -> DatasetDict:
    train_dataset = _find_split(raw_dataset, ("train",))
    if train_dataset is None:
        raise ValueError("Local file loading requires a train split from train_file.")

    validation_dataset = _find_split(raw_dataset, ("validation", "valid", "dev"))
    test_dataset = _find_split(raw_dataset, ("test",))

    if validation_dataset is None:
        if len(train_dataset) >= 2:
            train_dataset, validation_dataset = _split_dataset(
                train_dataset,
                test_size=0.1,
                seed=seed,
            )
        elif test_dataset is not None:
            LOGGER.warning(
                "Train split is too small to create validation. "
                "Using test split as validation temporarily."
            )
            validation_dataset = test_dataset
        else:
            LOGGER.warning(
                "Train split is too small and no test file was provided. "
                "Using train split as validation temporarily."
            )
            validation_dataset = train_dataset

    if test_dataset is None:
        if len(validation_dataset) >= 2:
            validation_dataset, test_dataset = _split_dataset(
                validation_dataset,
                test_size=0.2,
                seed=seed,
            )
        else:
            LOGGER.warning(
                "Validation split is too small to create test. "
                "Using validation split as test temporarily."
            )
            test_dataset = validation_dataset

    return DatasetDict(
        {
            "train": train_dataset,
            "validation": validation_dataset,
            "test": test_dataset,
        }
    )


def load_summarization_dataset(
    dataset_name: str | None = None,
    train_file: str | None = None,
    validation_file: str | None = None,
    test_file: str | None = None,
    train_subset_size: int | None = None,
    eval_subset_size: int | None = None,
    test_subset_size: int | None = None,
    seed: int = 42,
) -> DatasetDict:
    if train_file is not None:
        data_files = {"train": train_file}

        if validation_file is not None:
            data_files["validation"] = validation_file

        if test_file is not None:
            data_files["test"] = test_file

        loader_name = _get_loader_name(train_file)
        raw_dataset = load_dataset(loader_name, data_files=data_files)
        is_local_file_dataset = True
    else:
        if dataset_name is None:
            raise ValueError("Either dataset_name or train_file must be provided.")
        raw_dataset = load_dataset(dataset_name)
        is_local_file_dataset = False

    if not isinstance(raw_dataset, DatasetDict):
        raw_dataset = DatasetDict({"train": raw_dataset})

    dataset = (
        _normalize_local_file_splits(raw_dataset, seed=seed)
        if is_local_file_dataset
        else _normalize_hf_splits(raw_dataset, seed=seed)
    )
    return DatasetDict(
        {
            "train": _select_subset(dataset["train"], train_subset_size, seed, shuffle=True),
            "validation": _select_subset(
                dataset["validation"],
                eval_subset_size,
                seed,
                shuffle=False,
            ),
            "test": _select_subset(dataset["test"], test_subset_size, seed, shuffle=False),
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

# Tìm xem cột nào là văn bản dài, cột nào là summary.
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
            "Cannot infer document/summary columns. "
            f"Missing: {', '.join(missing)}. Available columns: {columns}. "
            "Please pass --document_column and --summary_column."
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
