#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改下方参数：单机双卡，GPU 编号与每机进程数保持一致。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

# 训练/验证目录分别合并当前层的全部 .json 清单。
# 每卡 batch=4，累积=4，双卡有效全局 batch=32。
# 断点续训时添加 --resume_from_checkpoint output/distillation/canary-180m-flash/checkpoint-1000。
# lora_enable=True 仅训练学生适配器；恢复时保持相同 student_model。
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_distil.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/CommonVoice/train.json \
    --test_data dataset/devset/CommonVoice \
    --output_dir output_commonvoice/distillation_lambda0 \
    --language en \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 2 \
    --num_workers 4 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --fp16 True \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 1000 \
    --save_steps 1000 \
    --logging_steps 100 \
    --lambda 0 \
    --temperature 1.5 \
    # --resume_from_checkpoint output/run/checkpoint-1000
