#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单进程 FP32；直接修改参数。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU

# 策略为 model/qformer_policy_v3.py：student/teacher hidden states 用 cross-attention 融合
# （student 为 query，teacher 为 key/value），输出 logit-normal：w = sigmoid(z), z ~ N(loc, std)。
# 新建策略初始均值由 qformer_init_weight 指定，logit std=1.5；sampling_temperature 直接乘 std。
# CommonVoice：train_80 训练，val_20 算奖励，devset 选 checkpoint，testset 留作最终测试。
# train_80 过滤后 918258 条；batch 8、inner_steps 1 时 3 epoch ≈ 344347 iter（有放回采样）。
python train_grpo_distill_v3_3.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/CommonVoice/train_80.json \
    --reward_data dataset/trainset/CommonVoice/val_20.json \
    --test_data dataset/devset/CommonVoice/dev.json \
    --output_dir output_commonvoice/grpo_distill_v3_3_crossattn_init0.1 \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 2e-6 \
    --policy_learning_rate 1e-4 \
    --num_iterations 344347 \
    --inner_steps 1 \
    --policy_update_steps 4 \
    --num_generations 6 \
    --reward_batches 8 \
    --max_tokens 448 \
    --qformer_hidden_size 256 \
    --qformer_layers 2 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.1 \
    --temperature 1.5 \
    --sampling_temperature 1.0 \
    --beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    --weight_decay 0.0 \
    --max_grad_norm 1.0 \
    --max_new_tokens 128 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 5000 \
    --save_steps 5000 \
    --seed 42
