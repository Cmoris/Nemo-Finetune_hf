#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" train.py \
  --train_data dataset/train.json \
  --test_data dataset/test.json \
  --architecture transformer \
  --max_audio_len 30 \
  --output_dir output/transformer_logmel \
  --language English \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 4 \
  --learning_rate 3e-4 \
  --warmup_steps 0 \
  --warmup_ratio 0.1 \
  --logging_steps 50 \
  --num_train_epochs 30 \
  --eval_steps 1000 \
  --save_steps 1000 \
  --save_total_limit 3 \
  --num_workers 4 \
  --resume_from_checkpoint auto \
  --report_to none \
  --fp16 false \
  --bf16 true
