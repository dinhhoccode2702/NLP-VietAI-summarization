#!/usr/bin/env bash
set -euo pipefail

CONFIGS=(
  "configs/robust/vit5_robust00_baseline_full.yaml"
  "configs/robust/vit5_robust01_label_smoothing.yaml"
  "configs/robust/vit5_robust02_conservative_lr.yaml"
  "configs/robust/vit5_robust03_short_source_regularized.yaml"
  "configs/robust/vit5_robust04_decoding_control.yaml"
)

for config in "${CONFIGS[@]}"; do
  echo "Running ${config}"
  python -m src.train_pretrained --config "${config}"
done

python -m src.collect_experiment_results \
  --results_root results \
  --output results/robust_experiment_summary.csv
