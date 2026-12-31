#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单进程 FP32；主 student/teacher 永久冻结，只有临时 student 做虚拟更新。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU

# inner_steps 为 look-ahead 深度；policy_update_steps 为每组奖励的策略优化次数。
# test_data 用于固定样本上的 policy look-ahead 验证，不训练主 ASR。
# checkpoint 只保存 qformer_policy.pt；不支持完整续训。
# 加载策略开始新运行：添加 --qformer_model 指向策略文件或目录。
python train_policy.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output/train_policy_t3 \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --num_workers 4 \
    --pin_memory True \
    --learning_rate 1e-4 \
    --policy_learning_rate 1e-4 \
    --num_iterations 3000 \
    --inner_steps 1 \
    --policy_update_steps 4 \
    --num_generations 4 \
    --reward_batches 8 \
    --max_tokens 448 \
    --qformer_hidden_size 256 \
    --qformer_layers 2 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --temperature 1.5 \
    --sampling_temperature 3 \
    --beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    --weight_decay 0.0 \
    --max_grad_norm 1.0 \
    --max_new_tokens 128 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 1000 \
    --save_steps 1000 \
    --seed 42
