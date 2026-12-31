#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单卡；学习参数与 scripts/train_distill.sh 对齐，直接修改下方参数。
# lambda 为 CE 权重（与 train_distil.py --lambda 相同），KD 权重 = 1 - lambda。
# 每个 trial：同一批 steps x batch 条训练数据，对每个 lambda 从同一状态训练 steps 步，再测 WER。
# start_step=50：学习率调度快进到 warmup 结束（峰值 1e-4），总步数 max_steps 与 3 epoch 完整训练一致。
# 训练中期的状态：取消最后一行注释，传 train_distil 的检查点（同时恢复 optimizer/scheduler/scaler）。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1

python -u probe_kd_weight_wer.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --probe_data dataset/devset/LibriSpeech/dev-clean.json \
    --output_dir results/kd_weight_probe/librispeech_wer_init \
    --language en \
    --task transcribe \
    --lambdas 0,0.1,0.3,0.5,0.7,1 \
    --num_trials 20 \
    --steps 20 \
    --per_device_train_batch_size 20 \
    --per_device_eval_batch_size 16 \
    --probe_size 128 \
    --num_workers 4 \
    --learning_rate 1e-4 \
    --warmup_steps 50 \
    --max_steps 10314 \
    --start_step 50 \
    --weight_decay 0.0 \
    --max_grad_norm 1.0 \
    --temperature 1.5 \
    --fp16 True \
    --max_new_tokens 128 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --num_bins 3 \
    --seed 42
