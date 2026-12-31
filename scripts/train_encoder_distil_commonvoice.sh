#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改下方参数：GPU 编号数量与 nproc_per_node 保持一致。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

# 损失 = lambda * CE + (1 - lambda) * 编码器 KL；不做解码器蒸馏，教师只运行编码器。
# CE 反传到整个学生模型；编码器 KL 只影响编码器（及投影层）。
# 断点续训时添加 --resume_from_checkpoint output/encoder_distillation/canary-180m-flash/checkpoint-1000。
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_encoder_distil.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/CommonVoice/train.json \
	--test_data dataset/devset/CommonVoice \
	--output_dir output_commonvoice/encoder_distillation \
    --language en \
    --per_device_train_batch_size 12 \
    --per_device_eval_batch_size 12 \
    --gradient_accumulation_steps 1 \
    --num_workers 4 \
    --learning_rate 1e-5 \
    --num_train_epochs 3 \
    --fp16 True \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 50000 \
    --save_steps 50000 \
    --logging_steps 100 \
    --lambda 0.5
