#!/bin/bash

set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
torchrun --nproc_per_node="${NPROC_PER_NODE:-2}" --master_port=29500 finetune.py \
    --learning_rate 1e-4 \
    --warmup_steps 50 \
    --num_workers 8 \
    --save_steps 1000 \
    --eval_steps 1000 \
    --base_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --test_data dataset/devset/LibriSpeech \
    --fp16 True \
    --use_8bit False \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 32 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 3 \
    --lora_enable False \
    --language en \
    --output_dir output/finetune
