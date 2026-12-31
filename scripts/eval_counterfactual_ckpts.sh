#!/bin/bash
# 逐个评估中间检查点的 WER，结果写入 results/counterfactual_kd_greedy/checkpoint-XXXX.jsonl
RUN_DIR="${RUN_DIR:-output/counterfactual_kd_greedy}"
RESULT_DIR=results/counterfactual_kd_greedy

mkdir -p ${RESULT_DIR}
for CKPT in $(ls -d ${RUN_DIR}/checkpoint-[0-9]* | sort -t- -k2 -n); do
    NAME=$(basename ${CKPT})
    echo "==== ${NAME} ===="
    CUDA_VISIBLE_DEVICES=0 python evaluation.py \
        --model_path ${CKPT} \
        --base_model nvidia/canary-180m-flash \
        --lora_enable False \
        --test_data dataset/testset/LibriSpeech \
        --batch_size 16 \
        --num_workers 2 \
        --language en \
        --metric wer \
        --max_new_tokens 255 \
        --min_audio_len 0.5 \
        --max_audio_len 30 \
        --local_files_only False \
        --remove_pun True \
        --result_path ${RESULT_DIR}/${NAME}.jsonl
done
