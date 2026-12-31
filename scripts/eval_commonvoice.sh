# GPU列表与进程数保持一致；batch_size、num_workers为每张GPU的配置。
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-1}" evaluation.py \
    --model_path output_commonvoice/distillation_lambda0/checkpoint-final \
    --base_model nvidia/canary-180m-flash \
    --lora_enable False \
    --test_data dataset/testset/CommonVoice \
    --batch_size 8 \
    --num_workers 8 \
    --language en \
    --metric wer \
    --max_new_tokens 255 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --local_files_only False \
    --remove_pun True \
    --result_path ./results_commonvoice/results_grpo_sft_cispo/canary-180m-flash.jsonl
