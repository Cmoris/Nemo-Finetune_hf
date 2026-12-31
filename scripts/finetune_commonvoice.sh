#!/bin/bash

set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
torchrun --nproc_per_node="${NPROC_PER_NODE:-1}" --master_port=29500 finetune.py \
    --learning_rate 1e-4 \
    --warmup_steps 500 \
    --num_workers 4 \
    --save_steps 10000 \
    --eval_steps 10000 \
    --base_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/CommonVoice \
    --test_data dataset/devset/CommonVoice \
    --fp16 True \
    --use_8bit False \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 30 \
    --lora_enable False \
    --language en \
    --output_dir output_commonvoice/finetune
