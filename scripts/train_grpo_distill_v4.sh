#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单进程 FP32；直接修改下方参数，需要提前激活 ASR Python 环境。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU

# 每条语音一个 Beta 权重，不是每个 token，也不是整个 batch 一个权重。
# Conv2d 聚合有效 query；每条语音采样一个 w，广播到其有效 token。
# student loss = (1-w)*CE + w*T^2*KL。
# 每个候选虚拟更新 2 步，固定奖励训练 policy 4 次，再用新均值更新主 student。
# 延用稳定的 student LR=2e-6；WER 奖励保持不变，仍可能出现组内平局。
# 仅加载策略：添加 --qformer_model，必须是本版 sentence_conv checkpoint。
# 完整续训：添加 --resume_from_checkpoint，必须是本版 v4 checkpoint。
# 不兼容 token-level v2/v3 policy；不能直接加载其 Q-Former checkpoint。
# dev-other 用于 checkpoint 选择，最终测试应另留独立数据集。
python train_grpo_distill_v4.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output_try/grpo_distill_v4_sentence_t2 \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --num_workers 4 \
    --pin_memory True \
    --learning_rate 2e-6 \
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
    --sampling_temperature 2.0 \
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
