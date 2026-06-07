#!/usr/bin/env bash
set -e

python -m src.train_pretrained \
  --config configs/pretrained_vit5_parquet.yaml \
  --train_file "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/train.parquet" \
  --validation_file "/kaggle/input/datasets/nguynngcdinh/nlp-summarization-parquet/valid.parquet" \
  --train_subset_size 10000 \
  --eval_subset_size 1000 \
  --test_subset_size 1000 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 3 \
  --fp16 true
