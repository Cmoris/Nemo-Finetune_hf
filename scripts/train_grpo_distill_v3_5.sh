#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 多卡数据并行（torchrun）；--bf16 True：teacher bf16 + student 前向 bf16 autocast，FP32 主权重/损失/策略；直接修改参数。每张卡需容纳 teacher、主 student、一个临时 student。
# nproc_per_node 必须等于 CUDA_VISIBLE_DEVICES 中的卡数。
# per_device_* batch 是每张卡的 batch，全局 batch = 8 x 卡数（2 卡 = 16）。
# 相对单卡 92820 iter / eval 7500，2 卡减半，样本总量不变。断点续训必须用相同卡数。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1
# 避免 spawn worker 中 Conda MKL 的 INTEL 线程层与 PyTorch libgomp 冲突。
export MKL_THREADING_LAYER=GNU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# v3 + Ada-KD 先验：logit(w) = logit(alpha_i) + delta，策略（logit-normal，qformer_policy_v2）只学残差 delta。
# alpha_i = exp(-exp(k*(x_i - t)/2))，x_i 为样本教师平均 CE，t 为全训练集教师 loss
# （results/teacher_loss_librispeech.json），k 随迭代从 k_start 线性降到 k_end。
# 新策略 delta 初始均值 0（logit std 1.5），即从 Ada-KD 出发；qformer_init_weight 必须为 0.5。
# 主 student 用中位数 sigmoid(logit(alpha)+loc) 作为权重，初始即为 alpha。
# reward 只用 WER_after - WER_before；beta 的 KL 项把 delta 拉回 0（即不偏离 Ada-KD 太远）。
# Obtain a token-weighted Canary teacher CE threshold on the training split.
LOSS_FILE="${LOSS_FILE:-results/teacher_loss_librispeech.json}"
THRESHOLD="${THRESHOLD:-$(python -c 'import json,sys;print(json.load(open(sys.argv[1],encoding="utf8"))["teacher_loss_threshold"])' "$LOSS_FILE")}"
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" train_grpo_distill_v3_5.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output/grpo_distill_v3_5_adaprior \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 1e-5 \
    --warmup_steps 50 \
    --policy_learning_rate 1e-4 \
    --num_iterations 52733 \
    --inner_steps 1 \
    --policy_update_steps 1 \
    --num_generations 4 \
    --reward_batches 2 \
    --max_tokens 448 \
    --qformer_hidden_size 256 \
    --qformer_layers 1 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.5 \
    --temperature 1.5 \
    --sampling_temperature 1.0 \
    --teacher_loss_threshold "$THRESHOLD" \
    --k_start 8.0 \
    --k_end -8.0 \
    --beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    --weight_decay 0.0 \
    --max_grad_norm 1.0 \
    --max_new_tokens 128 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 3750 \
    --save_steps 3750 \
    --seed 42 \
    --bf16 True
