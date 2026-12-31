#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改下方参数：单机双卡，GPU 数量与进程数保持一致。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=2

# 每卡 batch=4，累积=4，双卡有效全局 batch=32。
# lambda=0 为纯 on-policy KL；0.5 为真实标签 CE 与 on-policy KL 各占一半。
# 断点续训时添加 --resume_from_checkpoint output/onpolicy_distillation/checkpoint-1000。
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_onpolicy_distil.py \
	--teacher_model nvidia/canary-1b-v2 \
	--student_model nvidia/canary-180m-flash \
	--lora_enable False \
	--train_data dataset/trainset/CommonVoice \
	--test_data dataset/devset/CommonVoice \
	--output_dir output_commonvoice/onpolicy_distillation \
	--language en \
	--per_device_train_batch_size 4 \
	--per_device_eval_batch_size 4 \
	--gradient_accumulation_steps 4 \
	--num_workers 4 \
	--learning_rate 1e-4 \
	--num_train_epochs 3 \
	--fp16 True \
	--bf16 False \
	--timestamps False \
	--min_audio_len 0.5 \
	--max_audio_len 30 \
	--eval_steps 1000 \
	--save_steps 1000 \
	--logging_steps 100 \
	--lambda 0.5 \
	--temperature 1.5 \
	--max_new_tokens 128 \
	--generation_temperature 1.0
