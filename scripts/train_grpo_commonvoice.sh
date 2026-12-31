#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单机双卡：直接修改 GPU 编号和每机进程数。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

# base_model 可改为已合并的 SFT 模型目录；SFT LoRA 可添加 --initial_adapter。
# 每卡 8 条音频，每条生成 4 个候选；双卡累积 1 次，全局音频 batch=16。
# 断点续训：在最后一行参数后添加 --resume_from_checkpoint <output_dir>/canary-180m-flash/checkpoint-N，
# 且卡数、per_device_train_batch_size、gradient_accumulation_steps 须与原训练一致。
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_grpo.py \
    --base_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/CommonVoice/train.json \
    --test_data dataset/devset/CommonVoice \
    --output_dir output_commonvoice/grpo_sft_cispo \
    --language en \
    --task transcribe \
    --reward_metric wer \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --num_workers 4 \
    --learning_rate 1e-6 \
    --num_train_epochs 3 \
    --num_generations 4 \
    --max_new_tokens 128 \
    --temperature 1.0 \
    --beta 0.04 \
    --loss_type cispo \
    --fp16 True \
    --use_8bit False \
    --eval_steps 50000 \
    --save_steps 50000 \
    --logging_steps 100
