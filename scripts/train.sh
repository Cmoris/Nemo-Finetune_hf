#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train.py \
    --student_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/LibriSpeech \
    --test_data dataset/devset/LibriSpeech \
    --output_dir output/supervised \
    --language en \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --num_workers 4 \
    --learning_rate 1e-5 \
    --num_train_epochs 3 \
    --fp16 True \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 1000 \
    --save_steps 1000 \
    --logging_steps 100
