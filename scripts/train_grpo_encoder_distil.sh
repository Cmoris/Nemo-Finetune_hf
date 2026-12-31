#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 多卡数据并行（torchrun）；--bf16 True：teacher bf16 + student 前向 bf16 autocast，FP32 主权重/损失/策略；直接修改参数。每张卡需容纳 teacher、主 student、一个临时 student。
# nproc_per_node 必须等于 CUDA_VISIBLE_DEVICES 中的卡数；断点续训必须用相同卡数。
# per_device_* batch 是每张卡的 batch，全局 batch = 8 x 2 = 16。
# 3 epoch：LibriSpeech 960h 共 281241 条，281241 x 3 / 16 ≈ 52733 iter。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1
# 避免 spawn worker 中 Conda MKL 的 INTEL 线程层与 PyTorch libgomp 冲突。
export MKL_THREADING_LAYER=GNU

# Segment weights are applied to the encoder feature loss.
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" train_grpo_encoder_distil.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output/train_grpo_encoder_distil \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 2e-6 \
    --policy_learning_rate 1e-4 \
    --num_iterations 52733 \
    --inner_steps 1 \
    --policy_update_steps 1 \
    --num_generations 4 \
    --reward_batches 2 \
    --qformer_hidden_size 256 \
    --qformer_layers 1 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.5 \
    --sampling_temperature 3.0 \
    --beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    --weight_decay 0.0 \
    --max_grad_norm 1.0 \
    --max_new_tokens 128 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 2500 \
    --save_steps 2500 \
    --seed 42 \
    --bf16 True
