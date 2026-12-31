#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 直接修改下方参数。建议对初始学生和训练中期检查点各跑一次，对比结论。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1

python -u probe_kd_weight.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --dev_data dataset/devset/LibriSpeech \
    --output_dir results/kd_weight_probe/librispeech_init \
    --language en \
    --num_train_samples 300 \
    --num_dev_samples 64 \
    --dev_batch_size 16 \
    --weights 0,0.25,0.5,0.75,1 \
    --lr 1e-4 \
    --temperature 1.5 \
    --num_bins 5 \
    --seed 0

# CommonVoice：
# python -u probe_kd_weight.py \
#     --teacher_model nvidia/canary-1b-v2 \
#     --student_model nvidia/canary-180m-flash \
#     --train_data dataset/trainset/CommonVoice/train.json \
#     --dev_data dataset/devset/CommonVoice/dev.json \
#     --output_dir results/kd_weight_probe/commonvoice_init \
#     --language en \
#     --lr 1e-4
