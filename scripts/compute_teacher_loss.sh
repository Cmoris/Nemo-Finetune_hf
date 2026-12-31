#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单卡依次统计两个数据集；直接修改下方 GPU、batch size 和模型参数。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
mkdir -p results

# BF16 教师前向，使用模型内置 CE；显存不足时调小 batch_size。
echo "开始统计 LibriSpeech 教师 loss"
python -u compute_teacher_loss.py \
    --teacher_model nvidia/canary-1b-v2 \
    --dataset librispeech \
    --train_data dataset/trainset/LibriSpeech \
    --output results/teacher_loss_librispeech.json \
    --language en \
    --task transcribe \
    --batch_size 128 \
    --num_workers 8 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --device cuda \
    # > results/teacher_loss_librispeech.log 2>&1

echo "LibriSpeech 已完成，开始统计 CommonVoice 教师 loss"
python -u compute_teacher_loss.py \
    --teacher_model nvidia/canary-1b-v2 \
    --dataset commonvoice \
    --train_data dataset/trainset/CommonVoice/train.json \
    --output results/teacher_loss_commonvoice.json \
    --language en \
    --task transcribe \
    --batch_size 128 \
    --num_workers 8 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --device cuda \
    # > results/teacher_loss_commonvoice.log 2>&1

echo "两个数据集统计完成，JSON 中的 teacher_loss_threshold 即 t"
