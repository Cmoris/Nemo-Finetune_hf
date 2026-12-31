#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

# 与 scripts/eval.sh 相同的模型和数据；直接修改下面的参数。
# 多GPU时将 python 改为 torchrun --nproc_per_node="${NPROC_PER_NODE:-2}"，并设置 CUDA_VISIBLE_DEVICES=0,1。
CUDA_VISIBLE_DEVICES=0 python analyze_bad_cases.py \
    --model_path output/distillation/checkpoint-final \
    --base_model nvidia/canary-180m-flash \
    --lora_enable False \
    --test_data dataset/testset/CommonVoice \
    --batch_size 4 \
    --num_workers 8 \
    --language en \
    --max_new_tokens 255 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --local_files_only False \
    --duration_bins 0,2,5,10,15,20,25,30 \
    --label_length_unit words \
    --label_length_bins 0,5,10,20,30,50,100,200 \
    --bad_case_wer 0.3 \
    --output_dir results_commonvoice/bad_case_onplicy_distil
