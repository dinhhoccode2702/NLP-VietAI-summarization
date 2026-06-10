#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/robust/vit5_robust01_label_smoothing.yaml}"

python -m src.train_pretrained --config "${CONFIG_PATH}"
