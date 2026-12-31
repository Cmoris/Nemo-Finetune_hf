#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# CommonVoice 版：Beta 策略同时预测均值 μ 与浓度 κ（train_counterfactual_kd_beta_kappa.py）。
# 初始 μ=prior_mean、κ=beta_concentration；κ 限制在 [min_concentration, max_concentration]。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_counterfactual_kd_beta_kappa.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/CommonVoice/train.json \
    --test_data dataset/devset/CommonVoice \
    --output_dir output_commonvoice/counterfactual_kd_beta_kappa \
    --language en \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --num_workers 4 \
    --learning_rate 1e-5 \
    --num_train_epochs 3 \
    --fp16 False \
    --bf16 True \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 10000 \
    --save_steps 10000 \
    --logging_steps 100 \
    --lambda 0.5 \
    --temperature 1.5 \
    --policy_mode sample \
    --num_sampled_actions 4 \
    --prior_mean 0.5 \
    --beta_concentration 10 \
    --min_concentration 2 \
    --max_concentration 200 \
    --mean_reg 1.0 \
    --policy_input stats \
    --advantage group \
    --normalize_reward True \
    --reward_metric wer \
    --reward_max_new_tokens 128 \
    --virtual_update adamw \
    --cf_interval 1 \
    --policy_lr 1e-3 \
    --entropy_coef 0.01 \
    --real_action sample \
    --reward_holdout 5000 \
    --reward_batch_size 32 \
    --reward_num_workers 2
