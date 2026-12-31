#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单进程 FP32；直接修改参数。显存需容纳 teacher、主 student、一个临时 student。
export CUDA_VISIBLE_DEVICES=0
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
LOSS_FILE="${LOSS_FILE:-results/teacher_loss_commonvoice.json}"
THRESHOLD="${THRESHOLD:-$(python -c 'import json,sys;print(json.load(open(sys.argv[1],encoding="utf8"))["teacher_loss_threshold"])' "$LOSS_FILE")}"
python train_grpo_distill_v3_4.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/CommonVoice/train_80.json \
    --reward_data dataset/trainset/CommonVoice/val_20.json \
    --test_data dataset/devset/CommonVoice/dev.json \
    --output_dir output_commonvoice/grpo_distill_v3_4_adareward_init0.1 \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 2e-6 \
    --policy_learning_rate 1e-4 \
    --num_iterations 172176 \
    --inner_steps 1 \
    --policy_update_steps 1 \
    --num_generations 4 \
    --reward_batches 8 \
    --max_tokens 448 \
    --qformer_hidden_size 256 \
    --qformer_layers 1 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.1 \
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
    --eval_steps 5000 \
    --save_steps 5000 \
    --seed 42
