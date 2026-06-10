#!/usr/bin/env bash
set -e

CONFIGS=(
  "configs/experiments/vit5_exp01_baseline_10k.yaml"
  "configs/experiments/vit5_exp02_batch2_stable.yaml"
  "configs/experiments/vit5_exp03_full_4epoch.yaml"
  "configs/experiments/vit5_exp04_shorter_source.yaml"
  "configs/experiments/vit5_exp05_longer_summary_beam5.yaml"
)

for CONFIG_PATH in "${CONFIGS[@]}"; do
  echo "Running ${CONFIG_PATH}"
  python -m src.train_pretrained --config "${CONFIG_PATH}"
done

python -m src.collect_experiment_results \
  --results_root results \
  --output results/experiment_summary.csv
