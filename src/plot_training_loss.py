from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot train/eval loss from Trainer state.")
    parser.add_argument(
        "--trainer_state",
        type=str,
        default="checkpoints/vit5-summarization/trainer_state.json",
    )
    parser.add_argument("--output", type=str, default="results/loss_curve.png")
    return parser.parse_args()


def _extract_points(log_history: list[dict], key: str) -> tuple[list[float], list[float]]:
    steps = []
    values = []
    for record in log_history:
        if key in record:
            steps.append(float(record.get("step", len(steps) + 1)))
            values.append(float(record[key]))
    return steps, values


def main() -> None:
    args = parse_args()
    trainer_state_path = Path(args.trainer_state)
    output_path = Path(args.output)

    if not trainer_state_path.exists():
        print(f"Warning: trainer state file not found: {trainer_state_path}")
        return

    with trainer_state_path.open("r", encoding="utf-8") as file:
        trainer_state = json.load(file)

    log_history = trainer_state.get("log_history", [])
    if not isinstance(log_history, list):
        print("Warning: trainer_state.json does not contain a valid log_history list.")
        return

    train_steps, train_losses = _extract_points(log_history, "loss")
    eval_steps, eval_losses = _extract_points(log_history, "eval_loss")

    if not train_losses and not eval_losses:
        print("Warning: no train loss or eval loss found in log_history.")
        return

    plt.figure(figsize=(8, 5))
    if train_losses:
        plt.plot(train_steps, train_losses, marker="o", label="Train loss")
    if eval_losses:
        plt.plot(eval_steps, eval_losses, marker="o", label="Eval loss")

    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    ensure_dir(output_path.parent)
    plt.savefig(output_path, dpi=160)
    plt.close()
    print(f"Saved loss curve to {output_path}")


if __name__ == "__main__":
    main()
