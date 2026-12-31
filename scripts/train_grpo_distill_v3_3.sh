#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 多卡 FP32 数据并行（torchrun）；直接修改参数。
# nproc_per_node 必须等于 CUDA_VISIBLE_DEVICES 中的卡数；单卡时改成 0 和 1 即可。
# per_device_* batch 是每张卡的 batch，全局 batch = 8 x 卡数（2 卡 = 16）。
# 相对单卡 batch 8 / 61874 iter，2 卡把 iterations 和 eval/save 间隔减半，样本总量不变。
# 断点续训必须使用与 checkpoint 相同的卡数。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU

# 策略为 model/qformer_policy_v3.py：student/teacher hidden states 用 cross-attention 融合
# （student 为 query，teacher 为 key/value），输出 logit-normal：w = sigmoid(z), z ~ N(loc, std)。
# 新建策略初始均值由 qformer_init_weight 指定，logit std=1.5；
# sampling_temperature 直接乘 std，1.0 保持初始宽度，>1 会把更多样本推向 0/1。
# v1/v2 策略文件不能用 --qformer_model 加载。
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" train_grpo_distill_v3_3.py \
    --teacher_model nvidia/canary-1b-v2 \
    --student_model nvidia/canary-180m-flash \
    --train_data dataset/trainset/LibriSpeech \
    --reward_data dataset/devset/LibriSpeech/dev-clean.json \
    --test_data dataset/devset/LibriSpeech/dev-other.json \
    --output_dir output/grpo_distill_v3_3_crossattn_init0.1 \
    --language en \
    --task transcribe \
    --device cuda \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --num_workers 2 \
    --pin_memory True \
    --learning_rate 2e-6 \
    --policy_learning_rate 1e-4 \
    --num_iterations 30937 \
    --inner_steps 1 \
    --policy_update_steps 4 \
    --num_generations 6 \
    --reward_batches 8 \
    --max_tokens 448 \
    --qformer_hidden_size 256 \
    --qformer_layers 2 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.1 \
    --temperature 1.5 \
    --sampling_temperature 1.0 \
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
