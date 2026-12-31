#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改下方参数：单机双卡，GPU 数量与进程数保持一致。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=2

# 每卡 batch=4，累积=4，双卡有效全局 batch=32。
# loss = lambda * CE + (1-lambda) * (ratio * KL_on + (1-ratio) * KL_off)。
# 默认权重：CE 50%、on-policy KL 25%、off-policy KL 25%。
# on_policy_ratio=0 为 off-policy，1 为 on-policy；lambda=1 为纯 CE。
# 断点续训时添加 --resume_from_checkpoint output_commonvoice/mixed_distillation/canary-180m-flash/checkpoint-1000。
# lora_enable=True 仅训练学生适配器；恢复时保持相同 student_model。
torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_mixed_distil.py \
	--teacher_model nvidia/canary-1b-v2 \
	--student_model nvidia/canary-180m-flash \
	--lora_enable False \
	--train_data dataset/trainset/CommonVoice/train.json \
	--test_data dataset/devset/CommonVoice \
	--output_dir output_commonvoice/mixed_distillation \
	--language en \
	--per_device_train_batch_size 8 \
	--per_device_eval_batch_size 8 \
	--gradient_accumulation_steps 2 \
	--num_workers 2 \
	--learning_rate 1e-4 \
	--num_train_epochs 3 \
	--fp16 True \
	--bf16 False \
	--timestamps False \
	--min_audio_len 0.5 \
	--max_audio_len 30 \
	--eval_steps 50000 \
	--save_steps 50000 \
	--logging_steps 100 \
	--lambda 0.5 \
	--on_policy_ratio 0.5 \
	--temperature 1.5 \
	--max_new_tokens 128 \
	--generation_temperature 1.0
