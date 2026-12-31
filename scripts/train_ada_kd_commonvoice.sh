#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改下方参数：单机双卡，GPU 数量与进程数保持一致。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

# 每卡 batch=4，累积=4，双卡有效全局 batch=32。
# alpha 为 KL 权重；k 从正到负线性下降，从简单样本转向困难样本。
# teacher_loss_threshold 为论文阈值 t：1.0 仅为初值，建议替换为训练集教师 CE 均值。
# k_start/k_end 需按教师 loss 分布调节；lambda 只控制验证 CE 权重。
# 断点续训时添加 --resume_from_checkpoint output_commonvoice/ada_kd/canary-180m-flash/checkpoint-1000。
# Obtain a token-weighted Canary teacher CE threshold on the training split.
LOSS_FILE="${LOSS_FILE:-results/teacher_loss_commonvoice.json}"
THRESHOLD="${THRESHOLD:-$(python -c 'import json,sys;print(json.load(open(sys.argv[1],encoding="utf8"))["teacher_loss_threshold"])' "$LOSS_FILE")}"
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-1}" train_ada_kd.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/CommonVoice/train.json \
    --test_data dataset/devset/CommonVoice \
    --output_dir output_commonvoice/ada_kd \
    --language en \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 1 \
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
    --lambda 0.5 \
    --temperature 1.5 \
    --teacher_loss_threshold "$THRESHOLD" \
    --k_start 8.0 \
    --k_end -8.0
