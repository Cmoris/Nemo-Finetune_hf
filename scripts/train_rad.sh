#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改参数。精确 RAD 首版限单卡 FP32、梯度累积 1。
# 每条音频采样 4 条转写；完整 RAD 还会独立采样同样大小的 meta batch。
# 奖励为二值正确性：解码后的转写与参考完全一致为 1，否则为 0。
# 显存不足先用 LoRA 或更小的 Canary student；simple 无临时更新/meta rollout。
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=1

# 恢复时添加 --resume_from_checkpoint output/rad/canary-180m-flash/checkpoint-1000，
# 并保持相同 student_model、教师、数据和 RAD 参数。
python train_rad.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --lora_enable True \
    --train_data dataset/trainset/LibriSpeech \
    --test_data dataset/devset/LibriSpeech \
    --output_dir output/rad \
    --language en \
    --rad_variant rad \
    --rad_coefficient 0.1 \
    --initial_weight 0.0 \
    --num_generations 4 \
    --max_new_tokens 128 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-6 \
    --warmup_steps 0 \
    --num_train_epochs 3 \
    --num_workers 4 \
    --fp16 False \
    --bf16 False \
    --eval_steps 1000 \
    --save_steps 1000 \
    --logging_steps 10
