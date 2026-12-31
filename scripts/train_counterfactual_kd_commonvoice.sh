#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改下方参数。学习超参与 scripts/train_distill.sh 对齐。
# 第一阶段：--policy_mode enumerate（枚举 5 个权重，full-information bandit）。
# 第二阶段：改为 --policy_mode sample --num_sampled_actions 3（采样多个动作，REINFORCE），
#           并把 output_dir 改为 output/counterfactual_kd_sample。
# Reward 数据默认从训练集留出 reward_holdout 条（不参与训练）。
# 断点续训时添加 --resume_from_checkpoint <checkpoint 目录>，策略状态自动从 policy.pt 恢复。
# policy_input：stats（原统计量单层线性）或研究方案 v2 §3.4 的 A / B / C / D / D-topk；先比较 A 与 D。
# 虚拟更新与真实 AdamW 步一致（lr 调度、梯度裁剪、优化器状态），需 gradient_accumulation_steps=1。
# reward_metric：wer（reward batch 贪心解码，每个候选一次解码，较慢）或 ce。
# 当前：最初的反事实方案（stats + enumerate + fixed 基线 + CE 奖励 + 虚拟 SGD），
# 从 finetune checkpoint-2000 续训。续训会恢复 finetune 的 AdamW / scheduler / global_step；
# scheduler 的 base_lr 来自 checkpoint（1e-4），故 learning_rate 写成 1e-4 与实际一致。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" train_counterfactual_kd.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --lora_enable False \
    --train_data dataset/trainset/CommonVoice/train.json \
    --test_data dataset/devset/CommonVoice \
    --output_dir output_commonvoice/counterfactual_kd \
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
    --actions 0,0.25,0.5,0.75,1 \
    --policy_mode enumerate \
    --num_sampled_actions 3 \
    --policy_input stats \
    --policy_topk 16 \
    --advantage fixed \
    --baseline_weight 0.5 \
    --normalize_reward True \
    --reward_metric wer \
    --reward_max_new_tokens 128 \
    --virtual_update adamw \
    --cf_lr 1e-4 \
    --cf_interval 1 \
    --policy_lr 1e-3 \
    --entropy_coef 0.01 \
    --real_action sample \
    --reward_holdout 5000 \
    --reward_batch_size 32 \
    --reward_num_workers 2
