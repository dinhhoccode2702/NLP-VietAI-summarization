#!/bin/bash

python -m src.train_pretrained \
  --config configs/pretrained_vit5_base.yaml \
  --train_subset_size 10000 \
  --eval_subset_size 1000 \
  --test_subset_size 1000 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 3 \
  --fp16 true
