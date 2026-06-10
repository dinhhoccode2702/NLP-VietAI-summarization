#!/usr/bin/env bash
set -e

CONFIG_PATH="${1:-configs/experiments/vit5_exp01_baseline_10k.yaml}"

python -m src.train_pretrained --config "${CONFIG_PATH}"
