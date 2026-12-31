#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单进程 FP32；直接修改参数。显存需容纳 teacher、主 student、一个临时 student。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
# 避免 spawn worker 中 Conda MKL 的 INTEL 线程层与 PyTorch libgomp 冲突。
export MKL_THREADING_LAYER=GNU

# 编码器蒸馏：loss = CE + encoder_kd_coef * mean_s(w_s * MSE(proj(student_enc), teacher_enc))。
# 1500 帧按 encoder_pool_stride 平均池化成段：stride=10 -> 150 段，每段约 0.2s。
# w_s 为第 s 段的蒸馏强度，由 Beta Q-Former 输出；padding 帧也参与蒸馏。
# proj 为 768->1280 线性层，随机初始化，使用更大的 projection_learning_rate。
# proj 单独保存为 checkpoint 中的 encoder_kd_projection.pt。
# 奖励 = 虚拟 student 更新后 WER - 更新前 WER；奖励全相同时跳过 policy 更新。
python train_grpo_distill_v3_encoder.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output/grpo_distill_v3_encoder_init0.1 \
    --language en \
    --task transcribe \
    --device cuda \
    --bf16 True \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 64 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 2e-6 \
    --projection_learning_rate 1e-3 \
    --policy_learning_rate 1e-4 \
    --encoder_kd_coef 1.0 \
    --encoder_pool_stride 10 \
    --num_iterations 7735 \
    --inner_steps 1 \
    --policy_update_steps 1 \
    --num_generations 4 \
    --reward_batches 8 \
    --qformer_hidden_size 256 \
    --qformer_layers 1 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.1 \
    --sampling_temperature 3.0 \
    --beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    --weight_decay 0.0 \
    --max_grad_norm 1.0 \
    --max_new_tokens 128 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 500 \
    --save_steps 500 \
    --seed 42
