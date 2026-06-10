from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect experiment metrics into one CSV.")
    parser.add_argument("--results_root", type=str, default="results")
    parser.add_argument("--output", type=str, default="results/experiment_summary.csv")
    return parser.parse_args()


def _load_metrics(metrics_path: Path) -> dict:
    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    row = {"experiment": metrics_path.parent.name}
    for key, value in metrics.items():
        if isinstance(value, int | float):
            row[key] = value
    return row


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    output_path = Path(args.output)

    rows = []
    for metrics_path in sorted(results_root.glob("*/test_metrics.json")):
        rows.append(_load_metrics(metrics_path))

    if not rows:
        print(f"Warning: no test_metrics.json files found under {results_root}")
        return

    dataframe = pd.DataFrame(rows)
    preferred_columns = [
        "experiment",
        "test_loss",
        "test_rouge1",
        "test_rouge2",
        "test_rougeL",
        "test_gen_len",
        "test_runtime",
        "epoch",
    ]
    ordered_columns = [column for column in preferred_columns if column in dataframe.columns]
    remaining_columns = [column for column in dataframe.columns if column not in ordered_columns]
    dataframe = dataframe[ordered_columns + remaining_columns]

    ensure_dir(output_path.parent)
    dataframe.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved experiment summary to {output_path}")
    print(dataframe.to_string(index=False))


if __name__ == "__main__":
    main()
