from __future__ import annotations

import argparse
import inspect
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from src.dataset_utils import (
    detect_text_columns,
    load_summarization_dataset,
    preview_samples,
)
from src.metrics import build_compute_metrics
from src.utils import (
    ensure_dir,
    load_yaml_config,
    print_trainable_parameters,
    save_json,
    set_seed,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "model_name": "VietAI/vit5-base",
    "dataset_name": "nam194/vietnews",
    "train_file": None,
    "validation_file": None,
    "test_file": None,
    "document_column": None,
    "summary_column": None,
    "max_source_length": 512,
    "max_target_length": 128,
    "train_subset_size": 10000,
    "eval_subset_size": 1000,
    "test_subset_size": 1000,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 3e-5,
    "num_train_epochs": 3,
    "weight_decay": 0.01,
    "label_smoothing_factor": 0.0,
    "warmup_ratio": 0.0,
    "lr_scheduler_type": "linear",
    "max_grad_norm": 1.0,
    "early_stopping_patience": 0,
    "early_stopping_threshold": 0.0,
    "num_beams": 4,
    "min_target_length": 20,
    "no_repeat_ngram_size": 3,
    "length_penalty": 1.0,
    "repetition_penalty": 1.0,
    "fp16": True,
    "output_dir": "checkpoints/vit5-summarization",
    "final_model_dir": "outputs/vit5-summarization-final",
    "results_dir": "results",
    "num_sample_predictions": 20,
    "seed": 42,
}


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune VietAI/vit5-base for summarization.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--validation_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--document_column", type=str, default=None)
    parser.add_argument("--summary_column", type=str, default=None)
    parser.add_argument("--train_subset_size", type=int, default=None)
    parser.add_argument("--eval_subset_size", type=int, default=None)
    parser.add_argument("--test_subset_size", type=int, default=None)
    parser.add_argument("--max_source_length", type=int, default=None)
    parser.add_argument("--max_target_length", type=int, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--num_train_epochs", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--label_smoothing_factor", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    parser.add_argument("--lr_scheduler_type", type=str, default=None)
    parser.add_argument("--max_grad_norm", type=float, default=None)
    parser.add_argument("--early_stopping_patience", type=int, default=None)
    parser.add_argument("--early_stopping_threshold", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=None)
    parser.add_argument("--min_target_length", type=int, default=None)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=None)
    parser.add_argument("--length_penalty", type=float, default=None)
    parser.add_argument("--repetition_penalty", type=float, default=None)
    parser.add_argument("--fp16", type=str_to_bool, nargs="?", const=True, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--final_model_dir", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--num_sample_predictions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)

    if args.config:
        config.update(load_yaml_config(args.config))

    cli_values = vars(args)
    for key, value in cli_values.items():
        if key != "config" and value is not None:
            config[key] = value

    return config


def setup_logging() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def build_training_arguments(config: dict[str, Any]) -> Seq2SeqTrainingArguments:
    cuda_available = torch.cuda.is_available()
    use_fp16 = bool(config["fp16"]) and cuda_available

    if config["fp16"] and not cuda_available:
        LOGGER.info("fp16=True in config, but CUDA is not available. Using fp16=False.")

    args_kwargs: dict[str, Any] = {
        "output_dir": config["output_dir"],
        "per_device_train_batch_size": config["per_device_train_batch_size"],
        "per_device_eval_batch_size": config["per_device_eval_batch_size"],
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "learning_rate": config["learning_rate"],
        "num_train_epochs": config["num_train_epochs"],
        "weight_decay": config["weight_decay"],
        "label_smoothing_factor": config["label_smoothing_factor"],
        "warmup_ratio": config["warmup_ratio"],
        "lr_scheduler_type": config["lr_scheduler_type"],
        "max_grad_norm": config["max_grad_norm"],
        "save_strategy": "epoch",
        "logging_steps": 100,
        "predict_with_generate": True,
        "generation_max_length": config["max_target_length"],
        "generation_num_beams": config["num_beams"],
        "load_best_model_at_end": True,
        "metric_for_best_model": "rougeL",
        "greater_is_better": True,
        "save_total_limit": 2,
        "fp16": use_fp16,
        "report_to": "none",
    }

    parameters = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "eval_strategy" in parameters:
        args_kwargs["eval_strategy"] = "epoch"
    else:
        args_kwargs["evaluation_strategy"] = "epoch"

    try:
        return Seq2SeqTrainingArguments(**args_kwargs)
    except TypeError as error:
        if "eval_strategy" in str(error):
            args_kwargs.pop("eval_strategy", None)
            args_kwargs["evaluation_strategy"] = "epoch"
            return Seq2SeqTrainingArguments(**args_kwargs)
        if "evaluation_strategy" in str(error):
            args_kwargs.pop("evaluation_strategy", None)
            args_kwargs["eval_strategy"] = "epoch"
            return Seq2SeqTrainingArguments(**args_kwargs)
        raise


def preprocess_dataset(
    dataset_splits,
    tokenizer,
    document_column: str,
    summary_column: str,
    max_source_length: int,
    max_target_length: int,
):
    def preprocess_function(examples: dict[str, list[Any]]) -> dict[str, Any]:
        documents = ["" if value is None else str(value) for value in examples[document_column]]
        summaries = ["" if value is None else str(value) for value in examples[summary_column]]
        inputs = ["summarize: " + document for document in documents]

        model_inputs = tokenizer(
            inputs,
            max_length=max_source_length,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=summaries,
            max_length=max_target_length,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_splits = {}
    for split_name, split_dataset in dataset_splits.items():
        tokenized_splits[split_name] = split_dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=split_dataset.column_names,
            desc=f"Tokenizing {split_name}",
        )

    return tokenized_splits


def build_trainer(
    model,
    tokenizer,
    training_args: Seq2SeqTrainingArguments,
    train_dataset,
    eval_dataset,
    data_collator,
    compute_metrics,
    config: dict[str, Any],
) -> Seq2SeqTrainer:
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }

    parameters = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "processing_class" in parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    callbacks = []
    early_stopping_patience = int(config.get("early_stopping_patience") or 0)
    if early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience,
                early_stopping_threshold=float(
                    config.get("early_stopping_threshold", 0.0)
                ),
            )
        )

    if callbacks:
        trainer_kwargs["callbacks"] = callbacks

    return Seq2SeqTrainer(**trainer_kwargs)


def save_sample_predictions(
    model,
    tokenizer,
    test_dataset,
    document_column: str,
    summary_column: str,
    config: dict[str, Any],
    output_path: str | Path,
    num_samples: int = 5,
) -> None:
    device = next(model.parameters()).device
    model.eval()

    rows = []
    sample_count = min(num_samples, len(test_dataset))
    for sample in test_dataset.select(range(sample_count)):
        document = "" if sample[document_column] is None else str(sample[document_column])
        reference_summary = (
            "" if sample[summary_column] is None else str(sample[summary_column])
        )
        inputs = tokenizer(
            "summarize: " + document,
            max_length=config["max_source_length"],
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_length=config["max_target_length"],
                min_length=int(config.get("min_target_length", 20)),
                num_beams=config["num_beams"],
                no_repeat_ngram_size=int(config.get("no_repeat_ngram_size", 3)),
                length_penalty=float(config.get("length_penalty", 1.0)),
                repetition_penalty=float(config.get("repetition_penalty", 1.0)),
                early_stopping=True,
            )

        generated_summary = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        rows.append(
            {
                "document": document,
                "reference_summary": reference_summary,
                "generated_summary": generated_summary,
            }
        )

    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:
    setup_logging()
    args = parse_args()
    config = load_config(args)

    set_seed(int(config["seed"]))
    ensure_dir(config["output_dir"])
    ensure_dir(config["final_model_dir"])
    ensure_dir(config["results_dir"])
    save_json(config, Path(config["results_dir"]) / "training_config.json")

    LOGGER.info(
        "Loading dataset | dataset_name=%s train_file=%s",
        config.get("dataset_name"),
        config.get("train_file"),
    )
    dataset_splits = load_summarization_dataset(
        dataset_name=config.get("dataset_name"),
        train_file=config.get("train_file"),
        validation_file=config.get("validation_file"),
        test_file=config.get("test_file"),
        train_subset_size=config["train_subset_size"],
        eval_subset_size=config["eval_subset_size"],
        test_subset_size=config["test_subset_size"],
        seed=int(config["seed"]),
    )
    LOGGER.info("Dataset splits: %s", list(dataset_splits.keys()))
    for split_name, split_dataset in dataset_splits.items():
        LOGGER.info(
            "Split %s | num_rows=%d | columns=%s",
            split_name,
            len(split_dataset),
            split_dataset.column_names,
        )

    document_column, summary_column = detect_text_columns(
        dataset_splits["train"],
        document_column=config.get("document_column"),
        summary_column=config.get("summary_column"),
    )
    LOGGER.info("Using document column: %s", document_column)
    LOGGER.info("Using summary column: %s", summary_column)
    preview_samples(
        dataset_splits["train"],
        document_column,
        summary_column,
        num_samples=1,
    )

    LOGGER.info("Loading model and tokenizer: %s", config["model_name"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(config["model_name"])

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    model.generation_config.max_length = int(config["max_target_length"])
    model.generation_config.min_length = int(config.get("min_target_length", 20))
    model.generation_config.num_beams = int(config["num_beams"])
    model.generation_config.no_repeat_ngram_size = int(
        config.get("no_repeat_ngram_size", 3)
    )
    model.generation_config.length_penalty = float(config.get("length_penalty", 1.0))
    model.generation_config.repetition_penalty = float(
        config.get("repetition_penalty", 1.0)
    )
    model.generation_config.early_stopping = True

    print_trainable_parameters(model)

    tokenized_splits = preprocess_dataset(
        dataset_splits=dataset_splits,
        tokenizer=tokenizer,
        document_column=document_column,
        summary_column=summary_column,
        max_source_length=int(config["max_source_length"]),
        max_target_length=int(config["max_target_length"]),
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if bool(config["fp16"]) and torch.cuda.is_available() else None,
    )
    compute_metrics = build_compute_metrics(tokenizer)
    training_args = build_training_arguments(config)
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        train_dataset=tokenized_splits["train"],
        eval_dataset=tokenized_splits["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        config=config,
    )

    LOGGER.info("Starting training")
    train_result = trainer.train()
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    LOGGER.info("Evaluating on test set")
    test_metrics = trainer.evaluate(
        eval_dataset=tokenized_splits["test"],
        metric_key_prefix="test",
    )
    trainer.save_metrics("test", test_metrics)
    save_json(test_metrics, Path(config["results_dir"]) / "test_metrics.json")

    LOGGER.info("Saving final model to %s", config["final_model_dir"])
    trainer.save_model(config["final_model_dir"])
    tokenizer.save_pretrained(config["final_model_dir"])

    LOGGER.info("Saving sample predictions")
    save_sample_predictions(
        model=trainer.model,
        tokenizer=tokenizer,
        test_dataset=dataset_splits["test"],
        document_column=document_column,
        summary_column=summary_column,
        config=config,
        output_path=Path(config["results_dir"]) / "sample_predictions.csv",
        num_samples=int(config.get("num_sample_predictions", 20)),
    )

    LOGGER.info("Done")


if __name__ == "__main__":
    main()
