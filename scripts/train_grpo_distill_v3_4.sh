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
# 减少显存碎片；batch 64 仍 OOM 时调小 per_device_train_batch_size。
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# v3 + Ada-KD reward：reward = z(WER_after - WER_before) + ada_reward_coef * z(ada_cost)。
# ada_cost = mean_i |句内平均采样权重 w - alpha_i|，alpha_i = exp(-exp(k*(x_i - t)/2))。
# x_i 为当前样本的教师平均 CE，t 为全训练集教师 loss（results/teacher_loss_librispeech.json）。
# k 随迭代从 k_start 线性降到 k_end：前期偏向蒸馏简单样本，后期偏向困难样本。
# ada_reward_coef=0 等价于 v3。
# Obtain a token-weighted Canary teacher CE threshold on the training split.
LOSS_FILE="${LOSS_FILE:-results/teacher_loss_librispeech.json}"
THRESHOLD="${THRESHOLD:-$(python -c 'import json,sys;print(json.load(open(sys.argv[1],encoding="utf8"))["teacher_loss_threshold"])' "$LOSS_FILE")}"
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" train_grpo_distill_v3_4.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output/grpo_distill_v3_4_adareward_init0.5 \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 12 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 2e-6 \
    --warmup_steps 50 \
    --policy_learning_rate 1e-4 \
    --num_iterations 46410 \
    --inner_steps 1 \
    --policy_update_steps 1 \
    --num_generations 4 \
    --reward_batches 8 \
    --max_tokens 448 \
    --qformer_hidden_size 256 \
    --qformer_layers 1 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.5 \
    --temperature 1.5 \
    --sampling_temperature 3.0 \
    --teacher_loss_threshold "$THRESHOLD" \
    --k_start 8.0 \
    --k_end -8.0 \
    --ada_reward_coef 1.0 \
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
