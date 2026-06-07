from __future__ import annotations

from typing import Any

import evaluate
import numpy as np


def build_compute_metrics(tokenizer: Any):
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        pad_token_id = tokenizer.pad_token_id
        predictions = np.where(predictions != -100, predictions, pad_token_id)
        labels = np.where(labels != -100, labels, pad_token_id)

        decoded_predictions = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_predictions = [" ".join(pred.strip().split()) for pred in decoded_predictions]
        decoded_labels = [" ".join(label.strip().split()) for label in decoded_labels]

        rouge_scores = rouge.compute(
            predictions=decoded_predictions,
            references=decoded_labels,
            use_stemmer=False,
        )

        prediction_lengths = [
            int(np.count_nonzero(prediction != pad_token_id)) for prediction in predictions
        ]
        result = {
            "rouge1": rouge_scores["rouge1"],
            "rouge2": rouge_scores["rouge2"],
            "rougeL": rouge_scores["rougeL"],
            "gen_len": float(np.mean(prediction_lengths)) if prediction_lengths else 0.0,
        }

        return {key: round(float(value), 4) for key, value in result.items()}

    return compute_metrics
